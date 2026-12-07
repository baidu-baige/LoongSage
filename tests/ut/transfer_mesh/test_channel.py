"""Unit tests for transfer_mesh.channel (no multi-process, no real GPU required).

Tests buffer allocation, byte alignment, flush semantics, expandable-segment
detection, and zero-copy IPC receive setup using mocks to avoid actual
distributed communication. CUDA-dependent tests are skipped when no GPU is
present.
"""

import pickle
from unittest.mock import MagicMock

import pytest
import torch

from coda.transfer_mesh import channel as channel_mod
from coda.transfer_mesh.channel import (
    Role,
    TransferMeshChannel,
    _align_offset,
    _classic_ipc_segments,
    _expandable_segments_enabled,
)
from coda.transfer_mesh.protocol import MetaFrame, TensorSpec, str_to_dtype


def _make_sender(buffer_size_bytes: int) -> TransferMeshChannel:
    return TransferMeshChannel(
        master_addr="127.0.0.1", addr="127.0.0.1",
        gpu_id=0, world_size=2, rank=0,
        role=Role.SENDER, src_rank=0,
        buffer_size_bytes=buffer_size_bytes,
    )


def _capture_flushes(ch: TransferMeshChannel):
    """Replace _flush_bucket with a spy that snapshots (is_end, specs, payload) and resets state."""
    flushes: list[dict] = []

    def _fake_flush(is_end: bool = False) -> None:
        if not ch._pending_specs and not is_end:
            return
        payload = (
            ch._buffer[:ch._buffer_offset].clone()
            if ch._pending_specs and ch._buffer is not None
            else None
        )
        flushes.append({
            "is_end": is_end,
            "specs": list(ch._pending_specs),
            "payload": payload,
            "payload_numel": ch._buffer_offset,
        })
        ch._buffer = None
        ch._buffer_offset = 0
        ch._pending_specs.clear()

    ch._flush_bucket = _fake_flush
    return flushes


# ── Buffer allocation via send() ─────────────────────────────────────────────


class TestAllocateBuffer:
    """The staging buffer is dtype-agnostic: uint8, sized in bytes."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA")
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    def test_buffer_is_byte_sized_regardless_of_dtype(self, dtype):
        ch = _make_sender(buffer_size_bytes=1024)
        ch._flush_bucket = MagicMock()

        ch.send(("w", torch.randn(1, dtype=dtype, device="cuda:0")))

        assert ch._buffer.dtype == torch.uint8
        assert ch._buffer.numel() == 1024

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA")
    def test_buffer_grows_to_fit_an_oversized_tensor(self):
        ch = _make_sender(buffer_size_bytes=64)
        ch._flush_bucket = MagicMock()

        # 100 float32 elements = 400 bytes > the 64-byte nominal buffer.
        ch.send(("big", torch.randn(100, dtype=torch.float32, device="cuda:0")))

        assert ch._buffer.numel() == 400


# ── Byte alignment & mixed-dtype packing ─────────────────────────────────────


class TestAlignOffset:
    @pytest.mark.parametrize(
        "offset,align,expected",
        [
            (0, 1, 0),
            (3, 1, 3),
            (0, 2, 0),
            (1, 2, 2),
            (2, 2, 2),
            (3, 4, 4),
            (4, 4, 4),
            (5, 4, 8),
            (6, 4, 8),
            (9, 8, 16),
            (16, 8, 16),
        ],
    )
    def test_align_offset(self, offset, align, expected):
        assert _align_offset(offset, align) == expected


class TestSendPackingAndFlush:
    """Pure-CPU tests (using CPU staging buffers) so CI exercises send() packing."""

    @pytest.fixture
    def make_cpu_sender(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
        monkeypatch.setattr(channel_mod, "_EXPANDABLE_SEGMENTS", False)
        return _make_sender

    def test_send_none_flushes_with_is_end_true(self, make_cpu_sender):
        ch = make_cpu_sender(buffer_size_bytes=128)
        flushes = _capture_flushes(ch)

        ch.send(None)

        assert len(flushes) == 1
        assert flushes[0]["is_end"] is True
        assert flushes[0]["specs"] == []

    def test_send_raises_for_receiver_role(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
        ch = TransferMeshChannel(
            master_addr="127.0.0.1", addr="127.0.0.1",
            gpu_id=0, world_size=2, rank=1,
            role=Role.RECEIVER, src_rank=0,
        )
        with pytest.raises(RuntimeError, match="Only senders"):
            ch.send(None)

    def test_send_with_flush_true_packs_tensor_before_flushing(self, make_cpu_sender):
        ch = make_cpu_sender(buffer_size_bytes=1024)
        flushes = _capture_flushes(ch)

        t1 = torch.tensor([1.0, 2.0], dtype=torch.float32)
        t2 = torch.tensor([3.0, 4.0], dtype=torch.float32)
        ch.send(("t1", t1))
        ch.send(("t2", t2), flush=True)

        assert len(flushes) == 1
        assert flushes[0]["is_end"] is True
        assert [s.name for s in flushes[0]["specs"]] == ["t1", "t2"]

        payload = flushes[0]["payload"]
        unpacked = {}
        for spec in flushes[0]["specs"]:
            dtype = str_to_dtype(spec.dtype)
            raw = payload[spec.offset:spec.offset + spec.numel() * dtype.itemsize]
            unpacked[spec.name] = raw.view(dtype).view(spec.shape)
        assert torch.equal(unpacked["t1"], t1)
        assert torch.equal(unpacked["t2"], t2)

    def test_send_with_flush_true_after_bucket_overflow(self, make_cpu_sender):
        ch = make_cpu_sender(buffer_size_bytes=16)
        flushes = _capture_flushes(ch)

        t1 = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)  # 12 bytes
        t2 = torch.tensor([4.0, 5.0], dtype=torch.float32)       # 8 bytes -> overflows 16
        ch.send(("t1", t1))
        ch.send(("t2", t2), flush=True)

        assert len(flushes) == 2
        assert flushes[0]["is_end"] is False
        assert [s.name for s in flushes[0]["specs"]] == ["t1"]
        assert flushes[1]["is_end"] is True
        assert [s.name for s in flushes[1]["specs"]] == ["t2"]

    def test_send_oversized_tensor_with_flush_true_emits_single_end_bucket(self, make_cpu_sender):
        ch = make_cpu_sender(buffer_size_bytes=8)
        flushes = _capture_flushes(ch)

        big = torch.arange(10, dtype=torch.float32)  # 40 bytes > 8
        ch.send(("big", big), flush=True)

        assert len(flushes) == 1
        assert flushes[0]["is_end"] is True
        assert [s.name for s in flushes[0]["specs"]] == ["big"]

    def test_send_aligns_mixed_dtypes_for_receiver_view(self, make_cpu_sender):
        ch = make_cpu_sender(buffer_size_bytes=1024)
        flushes = _capture_flushes(ch)

        tensors = [
            ("u8", torch.tensor([7, 8, 9], dtype=torch.uint8)),            # 3B @ 0 -> end 3
            ("bf16", torch.tensor([1.5, -2.0, 3.25], dtype=torch.bfloat16)),  # 6B @ 4 -> end 10
            ("f32", torch.tensor([10.0, 20.0], dtype=torch.float32)),      # 8B @ 12 -> end 20
            ("i8", torch.tensor([-5], dtype=torch.int8)),                  # 1B @ 20 -> end 21
            ("f64", torch.tensor([3.14159, 2.71828], dtype=torch.float64)),  # 16B @ 24 -> end 40
            ("flag", torch.tensor([True, False, True], dtype=torch.bool)),  # 3B @ 40 -> end 43
            ("f16", torch.tensor([0.5, 1.5], dtype=torch.float16)),        # 4B @ 44 -> end 48
        ]
        for name, t in tensors[:-1]:
            ch.send((name, t))
        ch.send(tensors[-1], flush=True)

        assert len(flushes) == 1
        specs = flushes[0]["specs"]
        assert [s.offset for s in specs] == [0, 4, 12, 20, 24, 40, 44]
        assert flushes[0]["payload_numel"] == 48

        payload = flushes[0]["payload"]
        for (expected_name, expected_t), spec in zip(tensors, specs, strict=True):
            dtype = str_to_dtype(spec.dtype)
            assert spec.offset % dtype.itemsize == 0
            raw = payload[spec.offset:spec.offset + spec.numel() * dtype.itemsize]
            actual = raw.view(dtype).view(spec.shape).clone()
            assert spec.name == expected_name
            assert actual.dtype == expected_t.dtype
            assert torch.equal(actual, expected_t)

    def test_alignment_padding_triggers_flush_when_aligned_end_exceeds_buffer(self, make_cpu_sender):
        # 5 bytes of uint8 + 3 bytes alignment padding + 12 bytes of float32 = 20 > 16
        ch = make_cpu_sender(buffer_size_bytes=16)
        flushes = _capture_flushes(ch)

        ch.send(("u8", torch.arange(5, dtype=torch.uint8)))
        ch.send(("f32", torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)), flush=True)

        assert len(flushes) == 2
        assert flushes[0]["specs"][0].name == "u8"
        assert flushes[0]["specs"][0].offset == 0
        assert flushes[0]["payload_numel"] == 5
        assert flushes[1]["specs"][0].name == "f32"
        assert flushes[1]["specs"][0].offset == 0
        assert flushes[1]["payload_numel"] == 12

    def test_send_scalar_and_empty_tensors(self, make_cpu_sender):
        ch = make_cpu_sender(buffer_size_bytes=128)
        flushes = _capture_flushes(ch)

        scalar = torch.tensor(2.5, dtype=torch.bfloat16)
        empty = torch.empty((0, 4), dtype=torch.float32)
        vec = torch.tensor([1.0, 2.0], dtype=torch.float32)

        ch.send(("scalar", scalar))
        ch.send(("empty", empty))
        ch.send(("vec", vec), flush=True)

        assert len(flushes) == 1
        payload = flushes[0]["payload"]
        specs = flushes[0]["specs"]
        assert [s.offset for s in specs] == [0, 4, 4]
        for expected_t, spec in zip([scalar, empty, vec], specs, strict=True):
            dtype = str_to_dtype(spec.dtype)
            raw = payload[spec.offset:spec.offset + spec.numel() * dtype.itemsize]
            actual = raw.view(dtype).view(spec.shape).clone()
            assert actual.shape == expected_t.shape
            assert torch.equal(actual, expected_t)


# ── Allocator env var detection & _classic_ipc_segments ──────────────────────


class TestExpandableSegmentsConfig:
    def test_detects_pytorch_alloc_conf(self, monkeypatch):
        monkeypatch.setenv("PYTORCH_ALLOC_CONF", "max_split_size_mb:128,expandable_segments:True")
        monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
        assert _expandable_segments_enabled() is True

    def test_falls_back_to_legacy_pytorch_cuda_alloc_conf(self, monkeypatch):
        monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
        monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:true")
        assert _expandable_segments_enabled() is True

    def test_empty_pytorch_alloc_conf_falls_back_to_legacy(self, monkeypatch):
        monkeypatch.setenv("PYTORCH_ALLOC_CONF", "")
        monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        assert _expandable_segments_enabled() is True

    def test_pytorch_alloc_conf_takes_precedence_over_legacy(self, monkeypatch):
        monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:False")
        monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        assert _expandable_segments_enabled() is False

    def test_last_duplicate_entry_wins(self, monkeypatch):
        monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True,expandable_segments:False")
        monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
        assert _expandable_segments_enabled() is False

        monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:False,expandable_segments:True")
        assert _expandable_segments_enabled() is True

    def test_classic_ipc_segments_restores_on_exception(self, monkeypatch):
        calls = []
        monkeypatch.setattr(channel_mod, "_EXPANDABLE_SEGMENTS", True)
        monkeypatch.setattr(channel_mod, "_set_expandable_segments", lambda v: calls.append(v))

        with pytest.raises(RuntimeError, match="boom"):
            with _classic_ipc_segments():
                raise RuntimeError("boom")

        assert calls == [False, True]


# ── Zero-copy _recv_ipc shell allocation ─────────────────────────────────────


class TestRecvIpcZeroCopy:
    def test_recv_ipc_binds_shared_storage_without_preallocating_size(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
        ch = TransferMeshChannel(
            master_addr="127.0.0.1", addr="127.0.0.1",
            gpu_id=0, world_size=2, rank=1,
            role=Role.RECEIVER, src_rank=0,
        )
        ch._gloo_group = object()

        backing = torch.arange(32, dtype=torch.uint8)
        meta = MetaFrame(
            is_end=True,
            tensor_specs=[TensorSpec(name="w", shape=(4,), offset=0, dtype="torch.float32")],
            payload_numel=16,
        )
        handle_bytes = pickle.dumps({
            "ipc_handle": ("cpu", b"fake-handle"),
            "size": 16,
            "dtype": "torch.uint8",
            "shape": (16,),
            "meta": meta,
        })

        recv_calls = {"n": 0}

        def _fake_recv(buf, src, group):
            if recv_calls["n"] == 0:
                buf[0] = len(handle_bytes)
            else:
                buf.copy_(torch.tensor(list(handle_bytes), dtype=torch.uint8))
            recv_calls["n"] += 1

        empty_sizes = []
        real_empty = torch.empty

        def _spy_empty(*args, **kwargs):
            if kwargs.get("device") == "cpu" and kwargs.get("dtype") == torch.uint8:
                empty_sizes.append(args[0])
            return real_empty(*args, **kwargs)

        monkeypatch.setattr(channel_mod.dist, "recv", _fake_recv)
        monkeypatch.setattr(
            torch.storage.UntypedStorage,
            "_new_shared_cuda",
            classmethod(lambda cls, *args: backing.untyped_storage()),
        )
        monkeypatch.setattr(channel_mod.torch, "empty", _spy_empty)

        tensor, got_meta = ch._recv_ipc(sender_rank=0)

        # Must allocate a 0-element shell, not a 16-byte buffer, before set_(storage, 0, (16,))
        assert empty_sizes == [0]
        assert tensor.shape == (16,)
        assert torch.equal(tensor, backing[:16])
        assert got_meta.payload_numel == 16
