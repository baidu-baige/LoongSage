"""Unit tests for coda/data_factory/data_processor.py."""

from __future__ import annotations

import types
import unittest
from unittest.mock import patch

# ---------------------------------------------------------------------------
# Patch targets – used by tests that want to intercept torch calls made by
# coda.data_factory.data_processor without touching real torch globally.
# ---------------------------------------------------------------------------

class _StubScalar:
    def __init__(self, v):
        self._v = v

    def item(self):
        return self._v


class _StubTensor(list):
    def numel(self):
        return len(self)

    def sum(self):
        total = 0
        for v in self:
            total += v
        return _StubScalar(total)

    def __getitem__(self, index):
        item = super().__getitem__(index)
        return _StubTensor(item) if isinstance(index, slice) else item

    def clone(self):
        return _StubTensor(self)

    def to(self, *args, **kwargs):
        return self


_torch_mod = types.ModuleType("torch")
_torch_mod.long = "long"  # type: ignore[attr-defined]
_torch_mod.int = "int"  # type: ignore[attr-defined]
_torch_mod.int32 = "int32"  # type: ignore[attr-defined]
_torch_mod.tensor = lambda data, dtype=None, device=None: _StubTensor(data)  # type: ignore[attr-defined]
_torch_mod.frombuffer = lambda data, dtype=None: _StubTensor(data.tolist())  # type: ignore[attr-defined]
_torch_mod.get_default_dtype = lambda: "float"  # type: ignore[attr-defined]
_torch_mod.Tensor = _StubTensor  # type: ignore[attr-defined]
_torch_cuda = types.ModuleType("torch.cuda")
_torch_cuda.current_device = lambda: 0  # type: ignore[attr-defined]
_torch_mod.cuda = _torch_cuda  # type: ignore[attr-defined]

# ---------------------------------------------------------------------------
# Actual imports
# ---------------------------------------------------------------------------
from coda.agentflow.trajectory_store import (  # noqa: E402
    Segment,
    Trajectory,
    TrajectoryGroup,
    Triplet,
)
from coda.data_factory.data_processor import (  # noqa: E402
    put_dp_shards_to_ray,
    split_traj_group_by_dp,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# put_dp_shards_to_ray flattens each trajectory into per-trainable-Segment rows.
_EXPECTED_ROLLOUT_KEYS = {
    "prompt_id",
    "dp_local_traj_idx",
    "tokens",
    "loss_masks",
    "rollout_log_probs",
    "rollout_weight_versions",
    "rewards",
    "token_rewards",
    "response_lengths",
    "total_lengths",
    "metadata",
    "ds_indices",
}


def _make_triplet(ts: int = 0, te: int = 2, ls: int = 0, le: int = 2) -> Triplet:
    return Triplet(token_start=ts, token_end=te, logprob_start=ls, logprob_end=le)


def _make_trajectory(
    n_tokens: int,
    reward: float | None = 1.0,
    tid: str = "t0",
    pid: str = "p0",
    with_segments: bool = False,
    rollout_routed_experts = None,
) -> Trajectory:
    """Create a minimal Trajectory with one full-span trainable Segment.

    Real trajectories always have at least a root Segment; the source flatten
    (``put_dp_shards_to_ray``) only emits rows for trainable Segments.
    """
    trip = _make_triplet(0, n_tokens, 0, n_tokens)
    segs = [Segment(
        token_start=0, token_end=n_tokens,
        logprob_start=0, logprob_end=n_tokens, triplets=[trip],
    )]
    return Trajectory(
        trajectory_id=tid,
        prompt_id=pid,
        tokens=list(range(n_tokens)),
        loss_masks=[1] * n_tokens,
        rollout_log_probs=[-0.5] * n_tokens,
        rollout_weight_versions=[0] * n_tokens,
        reward=reward,
        token_rewards=[0.0] * (n_tokens - 1) + [reward or 0.0],
        rollout_routed_experts=rollout_routed_experts,
        segments=segs,
    )


def _make_group(prompt_id: str, token_counts: list[int], with_segments: bool = False) -> TrajectoryGroup:
    """Create a TrajectoryGroup whose trajectories have the given token counts."""
    trajs = [
        _make_trajectory(n, tid=f"{prompt_id}_t{i}", pid=prompt_id, with_segments=with_segments)
        for i, n in enumerate(token_counts)
    ]
    return TrajectoryGroup(prompt_id=prompt_id, trajectories=trajs)


def _fake_ray_put():
    """Return a (mock_ray, captured) pair; captured collects every dict passed to ray.put."""
    captured: list[dict] = []

    class _MockRay:
        put = staticmethod(lambda x: (captured.append(x), id(x))[1])

    return _MockRay(), captured


# ---------------------------------------------------------------------------
# Tests: put_dp_shards_to_ray
# ---------------------------------------------------------------------------

class TestPutDpShardsToRay(unittest.TestCase):

    def _shards(self, token_sums: list[int], dp_size: int) -> list[list[TrajectoryGroup]]:
        groups = [_make_group(f"p{i}", [n]) for i, n in enumerate(token_sums)]
        return split_traj_group_by_dp(groups, dp_size=dp_size, num_mini_batch=1)

    def test_dp_size_mismatch_raises(self):
        shards = self._shards([10, 20, 30, 40], dp_size=2)
        mock_ray, _ = _fake_ray_put()
        with patch("coda.data_factory.data_processor.ray", mock_ray):
            with self.assertRaises(AssertionError):
                put_dp_shards_to_ray(shards, dp_size=3)  # 2 shards vs dp_size=3

    # --- lengths ---

    def test_response_lengths_equals_loss_masks_len(self):
        group = _make_group("p0", [7, 4])
        mock_ray, captured = _fake_ray_put()
        with patch("coda.data_factory.data_processor.torch", _torch_mod):
            with patch("coda.data_factory.data_processor.ray", mock_ray):
                put_dp_shards_to_ray([[group]], dp_size=1)
        d = captured[0]
        for rl, lm in zip(d["response_lengths"], d["loss_masks"]):
            self.assertEqual(rl, len(lm))

    def test_total_lengths_equals_tokens_len(self):
        group = _make_group("p0", [7, 4])
        mock_ray, captured = _fake_ray_put()
        with patch("coda.data_factory.data_processor.torch", _torch_mod):
            with patch("coda.data_factory.data_processor.ray", mock_ray):
                put_dp_shards_to_ray([[group]], dp_size=1)
        d = captured[0]
        for tl, tok in zip(d["total_lengths"], d["tokens"]):
            self.assertEqual(tl, len(tok))

    def test_token_rewards_preserved(self):
        traj = _make_trajectory(n_tokens=5, reward=0.42, pid="p0")
        traj.token_rewards = [0.0, 0.0, 0.0, 0.0, 0.42]
        group = TrajectoryGroup(prompt_id="p0", trajectories=[traj])
        mock_ray, captured = _fake_ray_put()
        with patch("coda.data_factory.data_processor.torch", _torch_mod):
            with patch("coda.data_factory.data_processor.ray", mock_ray):
                put_dp_shards_to_ray([[group]], dp_size=1)
        self.assertEqual(captured[0]["token_rewards"][0], [0.0, 0.0, 0.0, 0.0, 0.42])

    # --- per-Segment flatten + dp_local_traj_idx ---

    def test_dp_local_traj_idx_and_segment_flatten(self):
        # traj0: 2 trainable Segments; traj1: 1 Segment → 3 rows.
        traj0 = _make_trajectory(n_tokens=10, pid="p0", tid="p0_t0")
        traj0.segments = [
            Segment(token_start=0, token_end=4, logprob_start=0, logprob_end=4, trainable=True),
            Segment(token_start=4, token_end=10, logprob_start=4, logprob_end=10, trainable=True),
        ]
        traj1 = _make_trajectory(n_tokens=5, pid="p0", tid="p0_t1")
        group = TrajectoryGroup(prompt_id="p0", trajectories=[traj0, traj1])
        mock_ray, captured = _fake_ray_put()
        with patch("coda.data_factory.data_processor.torch", _torch_mod):
            with patch("coda.data_factory.data_processor.ray", mock_ray):
                put_dp_shards_to_ray([[group]], dp_size=1)
        d = captured[0]
        self.assertEqual(d["dp_local_traj_idx"], [0, 0, 1])
        self.assertEqual(d["total_lengths"], [4, 6, 5])
        self.assertEqual(d["response_lengths"], [4, 6, 5])
        self.assertEqual(len(d["tokens"]), 3)
        # scalars are replicated across a trajectory's Segment rows
        self.assertEqual(d["prompt_id"], ["p0", "p0", "p0"])

    def test_non_trainable_segments_skipped(self):
        traj = _make_trajectory(n_tokens=10, pid="p0")
        traj.segments = [
            Segment(token_start=0, token_end=4, logprob_start=0, logprob_end=4, trainable=True),
            Segment(token_start=4, token_end=10, logprob_start=4, logprob_end=10, trainable=False),
        ]
        group = TrajectoryGroup(prompt_id="p0", trajectories=[traj])
        mock_ray, captured = _fake_ray_put()
        with patch("coda.data_factory.data_processor.torch", _torch_mod):
            with patch("coda.data_factory.data_processor.ray", mock_ray):
                put_dp_shards_to_ray([[group]], dp_size=1)
        d = captured[0]
        self.assertEqual(d["dp_local_traj_idx"], [0])
        self.assertEqual(d["total_lengths"], [4])
        self.assertEqual(set(d.keys()), _EXPECTED_ROLLOUT_KEYS)

    def test_rows_are_compact_and_r3_ships_as_numpy(self):
        import numpy as np
        import torch

        traj = _make_trajectory(
            n_tokens=6, pid="p0",
            rollout_routed_experts=torch.arange(12, dtype=torch.uint8).reshape(6, 2),
        )
        traj.segments = [
            Segment(token_start=0, token_end=3, logprob_start=0, logprob_end=3),
            Segment(token_start=3, token_end=6, logprob_start=3, logprob_end=6),
        ]
        mock_ray, captured = _fake_ray_put()
        with patch("coda.data_factory.data_processor.ray", mock_ray):
            put_dp_shards_to_ray([[TrajectoryGroup(prompt_id="p0", trajectories=[traj])]], dp_size=1)
        d = captured[0]
        experts = d["rollout_routed_experts"]
        self.assertTrue(all(isinstance(e, np.ndarray) for e in experts))
        self.assertEqual(experts[1].tolist(), [[6, 7], [8, 9], [10, 11]])
        # Each row owns just its own slice, not the whole trajectory's storage.
        self.assertEqual(d["tokens"][1].untyped_storage().nbytes(), 3 * 8)
        self.assertEqual(d["tokens"][1].tolist(), [3, 4, 5])

    # --- multimodal_train_inputs ---

    MM_PAD = 999

    @classmethod
    def _mm_traj(cls, traj, *items):
        """Attach `items` to `traj` and write the pad token over each item's token range."""
        for it in items:
            for i in range(it["token_start"], it["token_end"]):
                traj.tokens[i] = cls.MM_PAD
        traj.multimodal_train_inputs = list(items)
        return traj

    @staticmethod
    def _mm_item(token_start, token_end, n_patches, fill):
        import torch as real_torch

        return {
            "token_start": token_start,
            "token_end": token_end,
            "image_hash": f"h{fill}" * 4,
            "pad_id": 999,
            "tensors": {
                "pixel_values": real_torch.full((n_patches, 4), float(fill)),
                "image_grid_thw": real_torch.tensor([[1, 2, n_patches // 2]]),
            },
        }

    def _put_one_group(self, traj):
        group = TrajectoryGroup(prompt_id="p0", trajectories=[traj])
        mock_ray, captured = _fake_ray_put()
        with patch("coda.data_factory.data_processor.torch", _torch_mod):
            with patch("coda.data_factory.data_processor.ray", mock_ray):
                put_dp_shards_to_ray([[group]], dp_size=1)
        return captured[0]

    def test_multimodal_rows_aligned_to_segments(self):
        # Segment 0 holds image A, Segment 1 holds no image, Segment 2 holds image B.
        traj = _make_trajectory(n_tokens=30, pid="p0")
        traj.segments = [
            Segment(token_start=0, token_end=10, logprob_start=0, logprob_end=10, trainable=True),
            Segment(token_start=10, token_end=20, logprob_start=10, logprob_end=20, trainable=True),
            Segment(token_start=20, token_end=30, logprob_start=20, logprob_end=30, trainable=True),
        ]
        self._mm_traj(traj, self._mm_item(2, 6, 4, 1), self._mm_item(22, 28, 6, 2))
        d = self._put_one_group(traj)
        rows, table = d["multimodal_train_inputs"], d["image_table"]
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0], ["h1h1h1h1"])
        self.assertIsNone(rows[1])
        self.assertEqual(rows[2], ["h2h2h2h2"])
        self.assertEqual(set(table), {"h1h1h1h1", "h2h2h2h2"})
        self.assertEqual(table["h1h1h1h1"]["pixel_values"].shape, (4, 4))
        self.assertEqual(table["h2h2h2h2"]["pixel_values"].shape, (6, 4))
        self.assertEqual(table["h2h2h2h2"]["pixel_values"][0, 0].item(), 2.0)

    def test_multimodal_samples_sharing_an_image_share_one_table_entry(self):
        # Two samples of one prompt see the same image: both rows name the hash, the table holds it once.
        trajs = [self._mm_traj(_make_trajectory(n_tokens=10, pid="p0"), self._mm_item(2, 6, 4, 1)) for _ in range(2)]
        group = TrajectoryGroup(prompt_id="p0", trajectories=trajs)
        mock_ray, captured = _fake_ray_put()
        with patch("coda.data_factory.data_processor.torch", _torch_mod):
            with patch("coda.data_factory.data_processor.ray", mock_ray):
                put_dp_shards_to_ray([[group]], dp_size=1)
        d = captured[0]
        self.assertEqual(d["multimodal_train_inputs"], [["h1h1h1h1"], ["h1h1h1h1"]])
        self.assertEqual(list(d["image_table"]), ["h1h1h1h1"])

    def test_multimodal_keys_omitted_for_text_only(self):
        d = self._put_one_group(_make_trajectory(n_tokens=8, pid="p0"))
        self.assertNotIn("multimodal_train_inputs", d)
        self.assertNotIn("image_table", d)

    def test_multimodal_skips_non_trainable_segment(self):
        traj = _make_trajectory(n_tokens=20, pid="p0")
        traj.segments = [
            Segment(token_start=0, token_end=10, logprob_start=0, logprob_end=10, trainable=False),
            Segment(token_start=10, token_end=20, logprob_start=10, logprob_end=20, trainable=True),
        ]
        self._mm_traj(traj, self._mm_item(2, 6, 4, 1), self._mm_item(12, 16, 4, 2))
        d = self._put_one_group(traj)
        self.assertEqual(d["multimodal_train_inputs"], [["h2h2h2h2"]])
        self.assertEqual(list(d["image_table"]), ["h2h2h2h2"])

    def test_multimodal_pad_without_image_raises(self):
        traj = _make_trajectory(n_tokens=20, pid="p0")
        self._mm_traj(traj, self._mm_item(2, 6, 4, 1))
        traj.tokens[12:16] = [self.MM_PAD] * 4  # pad run whose image tensors are missing
        with self.assertRaisesRegex(ValueError, "pad tokens"):
            self._put_one_group(traj)


if __name__ == "__main__":
    unittest.main()
