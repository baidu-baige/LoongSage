"""Unit tests for transfer_mesh.channel (no multi-process, no real GPU required).

Tests buffer allocation via send() using mocks to avoid actual distributed
communication. CUDA-dependent tests are skipped when no GPU is present.
"""

import pytest
from unittest.mock import MagicMock, call, patch

import torch

from coda.transfer_mesh import channel
from coda.transfer_mesh.channel import (
    ChannelMeta,
    Role,
    TransferMeshChannel,
    _compute_rank,
)


@pytest.mark.parametrize("is_npu", [False, True])
def test_ipc_uses_device_allocator_config(monkeypatch, is_npu):
    monkeypatch.setattr(channel, "_is_npu", lambda: is_npu)
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.delenv("PYTORCH_NPU_ALLOC_CONF", raising=False)
    assert channel._expandable_segments_enabled() is not is_npu
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:False")
    monkeypatch.setenv("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
    assert channel._expandable_segments_enabled() is is_npu


def test_npu_ipc_restores_allocator_on_error(monkeypatch):
    monkeypatch.setattr(channel, "_is_npu", lambda: True)
    monkeypatch.setattr(channel, "_EXPANDABLE_SEGMENTS", True)
    monkeypatch.delenv("PYTORCH_NPU_ALLOC_CONF", raising=False)
    with patch.object(torch, "npu", create=True) as npu:
        with pytest.raises(RuntimeError, match="allocation failed"):
            with channel._classic_ipc_segments():
                raise RuntimeError("allocation failed")
        assert npu.memory._set_allocator_settings.call_args_list == [
            call("expandable_segments:False"), call("expandable_segments:True")
        ]


# ── Buffer allocation via send() ─────────────────────────────────────────────


class TestAllocateBuffer:
    """The staging buffer is dtype-agnostic: uint8, sized in bytes."""

    def _make_sender(self, buffer_size_bytes):
        return TransferMeshChannel(
            master_addr="127.0.0.1", addr="127.0.0.1",
            gpu_id=0, world_size=2, rank=0,
            role=Role.SENDER, src_rank=0,
            buffer_size_bytes=buffer_size_bytes,
        )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA")
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    def test_buffer_is_byte_sized_regardless_of_dtype(self, dtype):
        ch = self._make_sender(buffer_size_bytes=1024)
        ch._flush_bucket = MagicMock()

        ch.send(("w", torch.randn(1, dtype=dtype, device="cuda:0")))

        assert ch._buffer.dtype == torch.uint8
        assert ch._buffer.numel() == 1024

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA")
    def test_buffer_grows_to_fit_an_oversized_tensor(self):
        ch = self._make_sender(buffer_size_bytes=64)
        ch._flush_bucket = MagicMock()

        # 100 float32 elements = 400 bytes > the 64-byte nominal buffer.
        ch.send(("big", torch.randn(100, dtype=torch.float32, device="cuda:0")))

        assert ch._buffer.numel() == 400


# ── Rank assignment ──────────────────────────────────────────────────────────


class TestComputeRank:
    """The rank base may be derived or handed down; heterogeneous TP needs the latter."""

    @staticmethod
    def _patched_dist(rank: int, world_size: int):
        """Pretend torch.distributed is up with the given rank/world_size."""
        return patch.multiple(
            "coda.transfer_mesh.channel.dist",
            is_initialized=MagicMock(return_value=True),
            get_rank=MagicMock(return_value=rank),
            get_world_size=MagicMock(return_value=world_size),
        )

    def test_derived_base_is_used_when_rank_base_is_absent(self):
        """Pre-existing behaviour: engine_id * world_size, unchanged."""
        with self._patched_dist(rank=3, world_size=8):
            sender = _compute_rank(2, train_world_size=16, role=Role.SENDER)
            receiver = _compute_rank(2, train_world_size=16, role=Role.RECEIVER)
        assert sender == 2 * 8 + 3
        assert receiver == 2 * 8 + 3 + 16

    def test_explicit_base_overrides_the_derived_one(self):
        with self._patched_dist(rank=1, world_size=16):
            rank = _compute_rank(
                engine_id=3, train_world_size=16, role=Role.RECEIVER, rank_base=24
            )
        assert rank == 24 + 1 + 16

    def test_derived_base_overlaps_under_heterogeneous_tp(self):
        """Why the explicit base exists: the derived formula does not tile.

        prefill TP=8 on engines 0-1, decode TP=16 on engines 2-3. The derived base
        skips ranks 16..31 and runs past the end of the rollout range, so the
        rendezvous can never be completed.
        """
        derived = []
        for engine_id, world_size in [(0, 8), (1, 8), (2, 16), (3, 16)]:
            with self._patched_dist(rank=0, world_size=world_size):
                derived.append(_compute_rank(engine_id, 0, Role.SENDER))
        assert derived == [0, 8, 32, 48]  # expected 0, 8, 16, 32

    def test_explicit_bases_tile_the_rollout_range(self):
        """What the sender computes instead: contiguous, no gaps, no overlap."""
        plan = [(0, 8), (8, 8), (16, 16), (32, 16)]
        ranks = []
        for base, world_size in plan:
            for local_rank in range(world_size):
                with self._patched_dist(rank=local_rank, world_size=world_size):
                    ranks.append(
                        _compute_rank(
                            engine_id=0,
                            train_world_size=0,
                            role=Role.SENDER,
                            rank_base=base,
                        )
                    )
        assert sorted(ranks) == list(range(48))

    def test_uninitialized_distributed_raises(self):
        with patch.multiple(
            "coda.transfer_mesh.channel.dist",
            is_initialized=MagicMock(return_value=False),
        ):
            with pytest.raises(RuntimeError, match="torch.distributed is not initialized"):
                _compute_rank(0, 0, Role.SENDER, rank_base=0)


class TestChannelMetaDefaults:
    """``rank_base`` is optional so an unpatched receiver keeps the old behaviour."""

    def test_rank_base_defaults_to_none(self):
        meta = ChannelMeta(master_addr="127.0.0.1", world_size=4, train_world_size=2)
        assert meta.rank_base is None


@pytest.mark.parametrize("npu, expected", [(True, 10), (False, 2)])
def test_physical_device(monkeypatch, npu, expected):
    from coda.transfer_mesh.channel import _get_physical_gpu_id

    monkeypatch.setattr(torch, "npu", MagicMock(is_available=lambda: npu), raising=False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "8,9,10,11")
    assert _get_physical_gpu_id() == expected


@pytest.mark.parametrize("npu, backend", [(True, "hccl"), (False, "nccl")])
def test_cross_device_channel(monkeypatch, npu, backend):
    from coda.transfer_mesh import RankInfo

    monkeypatch.setattr("coda.transfer_mesh.channel._is_npu", lambda: npu)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    ch = TransferMeshChannel(master_addr="127.0.0.1", addr="127.0.0.1", gpu_id=0,
                             world_size=2, rank=0, role=Role.SENDER, src_rank=0)
    ch._create_pg = MagicMock()

    def gather(out, sender, group):
        out[:] = [sender, RankInfo(rank=1, gpu_id=8, ip=sender.ip, role=Role.RECEIVER)]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    ch.init_groups()
    assert [str(c.args[2]) for c in ch._create_pg.call_args_list] == ["gloo", backend, "gloo"]
    with patch.object(ch, "_broadcast_nccl_metadata"), patch.object(torch.cuda, "ipc_collect") as collect:
        ch.send(None, flush=True)
        collect.assert_called_once_with()


@pytest.mark.parametrize("backend", ["npu", "cuda"])
def test_colocated_ipc_bucket(monkeypatch, backend):
    """Exercise the actual wire format using CPU storage as the IPC mapping."""
    import pickle
    import coda.transfer_mesh.channel as channel
    from coda.transfer_mesh import MetaFrame, TensorSpec

    monkeypatch.setattr(channel, "_is_npu", lambda: backend == "npu")
    device = MagicMock()
    device.current_device.side_effect = [0, 3]
    monkeypatch.setattr(torch, "cuda", device)
    args = dict(master_addr="127.0.0.1", addr="127.0.0.1", gpu_id=3, world_size=2, src_rank=0)
    sender = TransferMeshChannel(**args, rank=0, role=Role.SENDER)
    receiver = TransferMeshChannel(**args, rank=1, role=Role.RECEIVER)
    sender._ipc_assignments = receiver._ipc_assignments = {0: [1]}
    empty = torch.empty

    def empty_on_cpu(*args, device=None, **kwargs):
        assert device in (None, 3)
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", empty_on_cpu)
    wire = []
    monkeypatch.setattr(channel.dist, "send", lambda tensor, **kwargs: wire.append(tensor.clone()))
    monkeypatch.setattr(channel.dist, "recv", lambda tensor, **kwargs: tensor.copy_(wire.pop(0)))

    values = torch.arange(4096, dtype=torch.float32)
    bucket = torch.cat([values.view(torch.uint8), torch.zeros(64, dtype=torch.uint8)])
    export = MagicMock(return_value=(0, b"ipc", 42))
    acquire = MagicMock(return_value=bucket.untyped_storage())
    monkeypatch.setattr(torch.UntypedStorage, f"_share_{backend}_", export, raising=False)
    monkeypatch.setattr(torch.UntypedStorage, f"_new_shared_{backend}", acquire, raising=False)
    sender._buffer = bucket
    sender._buffer_offset = values.nbytes
    sender._pending_specs = [TensorSpec("weight", (4096,), 0, "torch.float32")]
    sender._flush_bucket()
    sender.send(None, flush=True)

    export.assert_called_once()
    assert len(wire) == 4 and sum(t.nbytes for t in wire) < values.nbytes
    assert pickle.loads(wire[3].numpy().tobytes()) == {"meta": MetaFrame(is_end=True)}
    assert pickle.loads(wire[1].numpy().tobytes())["ipc_handle"] == export.return_value
    payload, meta = receiver._recv_ipc(0)
    acquire.assert_called_once_with(3, b"ipc", 42)
    assert payload.data_ptr() == bucket.data_ptr()
    assert meta.payload_numel == values.nbytes
    assert torch.equal(payload[:meta.payload_numel].view(torch.float32), values)
    device.ipc_collect.assert_called()

    # A final non-empty bucket is consumed before the stream terminates.
    sender._buffer = bucket
    sender._buffer_offset = values.nbytes
    sender._pending_specs = meta.tensor_specs
    wire.clear()
    sender.send(None, flush=True)
    (name, result), = receiver.get_iterator()
    assert name == "weight" and torch.equal(result, values)
    assert result.data_ptr() != payload.data_ptr()
    device.synchronize.assert_called_once_with(3)
    assert not wire

    # The sender serializes the handle once per bucket.
    export.reset_mock()
    sender._send_ipc(bucket, [1, 2], meta)
    export.assert_called_once()
    assert len(wire) == 4 and torch.equal(wire[1], wire[3])


@pytest.mark.parametrize("message", ["IPC mapping failed", "IPC EOF", "Closed"])
def test_ipc_stream_errors(monkeypatch, message):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    receiver = TransferMeshChannel("127.0.0.1", "127.0.0.1", 0, 2, 1, Role.RECEIVER, 0)
    receiver._ipc_assignments = {0: [1]}
    monkeypatch.setattr(receiver, "_recv_ipc", MagicMock(side_effect=RuntimeError(message)))
    if message == "IPC mapping failed":
        with pytest.raises(RuntimeError, match=message):
            next(receiver.get_iterator())
    else:
        assert list(receiver.get_iterator()) == []
