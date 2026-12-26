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
    device.synchronize.assert_has_calls([call(0), call(0), call(0), call(3)])
    assert device.synchronize.call_count == 4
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


# ── Regression tests for PG rank mapping, IPC sync/shape, alignment, TCPStore ─


def _make_cpu_channel(**kwargs) -> TransferMeshChannel:
    """Construct a TransferMeshChannel on CPU with torch.cuda.current_device mocked."""
    defaults = dict(
        master_addr="10.0.0.1",
        addr="10.0.0.1",
        gpu_id=0,
        world_size=2,
        rank=0,
        role=Role.SENDER,
        src_rank=0,
        buffer_size_bytes=1024,
    )
    defaults.update(kwargs)
    with patch("coda.transfer_mesh.channel.torch.cuda.current_device", return_value=torch.device("cpu")):
        return TransferMeshChannel(**defaults)


class TestProcessGroupRegistrationAndTCPStore:
    """Verify {global_rank: local_rank} mapping and src_addr for NCCL TCPStore."""

    def test_create_pg_registers_global_to_local_ranks(self):
        import datetime

        ch = _make_cpu_channel(rank=7, world_size=12)
        fake_pg = MagicMock()
        fake_world = MagicMock()
        fake_world.pg_group_ranks = {}
        fake_prefix_store = MagicMock()
        fake_new_pg_helper = MagicMock(return_value=(fake_pg, None))

        with (
            patch(
                "coda.transfer_mesh.channel._get_distributed_c10d_symbols",
                return_value=(fake_prefix_store, fake_new_pg_helper, fake_world),
            ),
            patch("coda.transfer_mesh.channel.dist.TCPStore") as mock_tcp_store,
        ):
            pg = ch._create_pg(
                participants=[3, 7, 11],
                local_rank=1,
                backend="gloo",
                master_addr="10.0.0.99",
                port_offset=2,
                group_name="test_grp",
                timeout=datetime.timedelta(seconds=30),
            )

        assert pg is fake_pg
        assert fake_world.pg_group_ranks[fake_pg] == {3: 0, 7: 1, 11: 2}
        mock_tcp_store.assert_called_once_with(
            "10.0.0.99",
            port=ch.gloo_port + 2,
            world_size=3,
            is_master=False,
            timeout=datetime.timedelta(seconds=30),
        )

    def test_init_groups_uses_src_rank_addr_for_nccl_subgroups(self):
        from coda.transfer_mesh.topology import RankInfo

        # Rank 0 is on 10.0.0.1 (master_addr), but src_rank=1 is on 10.0.0.2,
        # and NCCL receiver rank 2 is on 10.0.0.3.
        ch = _make_cpu_channel(
            master_addr="10.0.0.1",
            addr="10.0.0.3",
            gpu_id=0,
            world_size=3,
            rank=2,
            role=Role.RECEIVER,
            src_rank=1,
        )
        gathered_infos = [
            RankInfo(rank=0, gpu_id=0, ip="10.0.0.1", role=Role.SENDER),
            RankInfo(rank=1, gpu_id=0, ip="10.0.0.2", role=Role.SENDER),
            RankInfo(rank=2, gpu_id=0, ip="10.0.0.3", role=Role.RECEIVER),
        ]

        def fake_all_gather_object(output, obj, group=None):
            for i, info in enumerate(gathered_infos):
                output[i] = info

        fake_world = MagicMock()
        fake_world.pg_group_ranks = {}
        fake_new_pg_helper = MagicMock(side_effect=lambda *a, **kw: (MagicMock(), None))

        with (
            patch(
                "coda.transfer_mesh.channel._get_distributed_c10d_symbols",
                return_value=(MagicMock(), fake_new_pg_helper, fake_world),
            ),
            patch("coda.transfer_mesh.channel.dist.TCPStore") as mock_tcp_store,
            patch("coda.transfer_mesh.channel.dist.Backend", side_effect=lambda x: x),
            patch("coda.transfer_mesh.channel.dist.all_gather_object", side_effect=fake_all_gather_object),
        ):
            ch.init_groups()

        # 3 TCPStore calls: gloo (master_addr=10.0.0.1), nccl_data (10.0.0.2), nccl_meta (10.0.0.2)
        assert mock_tcp_store.call_count == 3
        gloo_call, nccl_data_call, nccl_meta_call = mock_tcp_store.call_args_list
        assert gloo_call.args[0] == "10.0.0.1"
        assert nccl_data_call.args[0] == "10.0.0.2"
        assert nccl_meta_call.args[0] == "10.0.0.2"


class TestFlushBucketSync:
    """Verify CUDA synchronize is called before _send_ipc to prevent IPC race."""

    def test_cuda_synchronize_called_before_send_ipc(self):
        ch = _make_cpu_channel(role=Role.SENDER, rank=0)
        ch._local_device = 0
        ch._ipc_assignments = {0: [1]}
        ch._buffer = torch.zeros(16, dtype=torch.uint8)
        ch._buffer_offset = 4
        from coda.transfer_mesh.protocol import TensorSpec
        ch._pending_specs = [TensorSpec(name="w", shape=(1,), offset=0, dtype="torch.float32")]

        call_order = []
        with (
            patch("coda.transfer_mesh.channel.torch.cuda.is_available", return_value=True),
            patch(
                "coda.transfer_mesh.channel.torch.cuda.synchronize",
                side_effect=lambda dev: call_order.append(("sync", dev)),
            ),
            patch("coda.transfer_mesh.channel.torch.cuda.ipc_collect"),
            patch.object(
                ch,
                "_send_ipc",
                side_effect=lambda *a, **kw: call_order.append(("send_ipc",)),
            ),
        ):
            ch._flush_bucket()

        assert call_order == [("sync", 0), ("send_ipc",)]


class TestBufferAlignment:
    """Verify _buffer_offset is aligned so raw_bytes.view(dtype) never fails."""

    def test_mixed_dtypes_pack_at_aligned_offsets_and_unpack(self):
        ch = _make_cpu_channel(buffer_size_bytes=128)
        flushed: list[tuple[torch.Tensor, list]] = []

        def capture_flush(is_end: bool = False):
            if ch._pending_specs and ch._buffer is not None:
                flushed.append((ch._buffer[:ch._buffer_offset].clone(), ch._pending_specs.copy()))
            ch._buffer = None
            ch._buffer_offset = 0
            ch._pending_specs.clear()

        ch._flush_bucket = capture_flush  # type: ignore[method-assign]

        t1 = torch.tensor([7], dtype=torch.uint8)
        t2 = torch.tensor([1.5, -2.5, 3.25], dtype=torch.float32)
        t3 = torch.tensor([100, -200], dtype=torch.int64)

        ch.send(("t1", t1))
        ch.send(("t2", t2))
        ch.send(("t3", t3))
        ch.send(None)

        assert len(flushed) == 1
        payload, specs = flushed[0]
        assert specs[0].offset == 0
        assert specs[1].offset % 16 == 0
        assert specs[2].offset % 16 == 0

        # Unpack exactly as get_iterator does
        from coda.transfer_mesh.protocol import str_to_dtype
        recovered = {}
        for spec in specs:
            dt = str_to_dtype(spec.dtype)
            nbytes = spec.numel() * dt.itemsize
            raw = payload[spec.offset:spec.offset + nbytes]
            recovered[spec.name] = raw.view(dt).view(spec.shape).clone()

        assert torch.equal(recovered["t1"], t1)
        assert torch.equal(recovered["t2"], t2)
        assert torch.equal(recovered["t3"], t3)

    def test_alignment_overflow_flushes_before_packing(self):
        ch = _make_cpu_channel(buffer_size_bytes=22)
        flushed_counts: list[int] = []

        def capture_flush(is_end: bool = False):
            if ch._pending_specs:
                flushed_counts.append(len(ch._pending_specs))
            ch._buffer = None
            ch._buffer_offset = 0
            ch._pending_specs.clear()

        ch._flush_bucket = capture_flush  # type: ignore[method-assign]

        # 1 byte at offset 0 -> _buffer_offset = 1
        ch.send(("t1", torch.tensor([1], dtype=torch.uint8)))
        # Next tensor is 8 bytes; aligned_offset = 16, 16 + 8 = 24 > 22 -> must flush first
        ch.send(("t2", torch.tensor([1.0, 2.0], dtype=torch.float32)))
        assert flushed_counts == [1]
        assert ch._buffer_offset == 8


class TestRecvIpcShape:
    """Verify _recv_ipc sizes tensor to exact numel rather than storage.nbytes()."""

    def test_recv_ipc_uses_exact_size_not_storage_nbytes(self):
        import pickle
        from coda.transfer_mesh.protocol import MetaFrame, TensorSpec

        ch = _make_cpu_channel(role=Role.RECEIVER, rank=1)
        meta = MetaFrame(
            is_end=True,
            tensor_specs=[TensorSpec(name="w", shape=(3,), offset=0, dtype="torch.float32")],
            payload_numel=12,
        )
        handle_bytes = pickle.dumps({
            "ipc_handle": (0, b"fake"),
            "size": 3,
            "dtype": "torch.float32",
            "shape": (3,),
            "meta": meta,
        })

        # Simulate CUDA IPC storage rounded up to 512 bytes (128 float32s)
        oversized_storage = torch.UntypedStorage(512)

        recv_calls = [0]

        def fake_recv(tensor, src=0, group=None):
            if recv_calls[0] == 0:
                tensor[0] = len(handle_bytes)
            else:
                tensor.copy_(torch.tensor(list(handle_bytes), dtype=torch.uint8))
            recv_calls[0] += 1

        with (
            patch("coda.transfer_mesh.channel.dist.recv", side_effect=fake_recv),
            patch(
                "torch.storage.UntypedStorage._new_shared_cuda",
                create=True,
                return_value=oversized_storage,
            ),
        ):
            tensor, recv_meta = ch._recv_ipc(sender_rank=0)

        assert tensor.shape == (3,)
        assert tensor.dtype == torch.float32
        assert recv_meta.is_end is True
