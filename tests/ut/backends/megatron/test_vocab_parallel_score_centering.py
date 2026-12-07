"""Unit tests for coda/backends/megatron/vocab_parallel_score_centering.py.

Runs on CPU: Megatron's parallel state is mocked, and TP > 1 is simulated with one thread per
TP rank exchanging tensors through a fake ``all_reduce``.
"""

import threading
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("megatron", reason="Megatron-Core is not installed")

from coda.algorithms.score_centering import (  # noqa: E402
    _IS_ONLY_METRICS,
    compute_centered_log_probs,
    is_weight_fn,
)
from coda.backends.megatron import cp_utils, logits_utils  # noqa: E402
from coda.backends.megatron import vocab_parallel_score_centering as vpsc  # noqa: E402

VOCAB = 16


class _FakeParallel:
    """Thread-per-(tp_rank, cp_rank) grid: ``all_reduce`` meets TP peers and ``all_gather`` meets CP peers."""

    def __init__(self, tp_size: int, cp_size: int = 1, default_cp_rank: int = 0):
        self.tp_size = tp_size
        self.cp_size = cp_size
        self._default_cp_rank = default_cp_rank
        self._tp_rank = threading.local()
        self._cp_rank = threading.local()
        self._tp_barriers = [threading.Barrier(tp_size) for _ in range(cp_size)]
        self._cp_barriers = [threading.Barrier(cp_size) for _ in range(tp_size)]
        self._tp_slots: list[dict[int, torch.Tensor]] = [{} for _ in range(cp_size)]
        self._cp_slots: list[dict[int, torch.Tensor]] = [{} for _ in range(tp_size)]

    def tp_rank(self) -> int:
        return getattr(self._tp_rank, "value", 0)

    def cp_rank(self) -> int:
        return getattr(self._cp_rank, "value", self._default_cp_rank)

    def all_reduce(self, tensor, op=torch.distributed.ReduceOp.SUM, group=None):
        cp_r, tp_r = self.cp_rank(), self.tp_rank()
        self._tp_slots[cp_r][tp_r] = tensor.clone()
        self._tp_barriers[cp_r].wait()
        stacked = torch.stack([self._tp_slots[cp_r][r] for r in range(self.tp_size)])
        self._tp_barriers[cp_r].wait()
        tensor.copy_(stacked.max(dim=0).values if op == torch.distributed.ReduceOp.MAX else stacked.sum(dim=0))

    def all_gather(self, tensor_list, tensor, group=None):
        tp_r, cp_r = self.tp_rank(), self.cp_rank()
        self._cp_slots[tp_r][cp_r] = tensor.clone()
        self._cp_barriers[tp_r].wait()
        for r in range(self.cp_size):
            tensor_list[r].copy_(self._cp_slots[tp_r][r])
        self._cp_barriers[tp_r].wait()

    def run(self, fn):
        """``fn(tp_rank)`` on every TP rank (with ``cp_size == 1``); results in TP rank order."""
        assert self.cp_size == 1
        return [self.run_grid(lambda tp_r, _cp_r: fn(tp_r))[(tp_r, 0)] for tp_r in range(self.tp_size)]

    def run_grid(self, fn):
        """``fn(tp_rank, cp_rank)`` on every (TP, CP) rank concurrently; results keyed by ``(tp_rank, cp_rank)``."""
        results: dict[tuple[int, int], object] = {}
        errors: list[BaseException] = []

        def target(tp_r: int, cp_r: int):
            self._tp_rank.value = tp_r
            self._cp_rank.value = cp_r
            try:
                results[(tp_r, cp_r)] = fn(tp_r, cp_r)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [
            threading.Thread(target=target, args=(tp_r, cp_r))
            for tp_r in range(self.tp_size)
            for cp_r in range(self.cp_size)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise errors[0]
        return results


@pytest.fixture
def parallel(monkeypatch):
    """Mocked parallel state; returns ``setup(tp_size, cp_rank, cp_size)`` and defaults to no parallelism."""
    mpu = MagicMock()
    monkeypatch.setattr(vpsc, "mpu", mpu)
    monkeypatch.setattr(cp_utils, "mpu", mpu)
    monkeypatch.setattr(logits_utils, "mpu", mpu)

    def setup(tp_size: int = 1, cp_rank: int = 0, cp_size: int = 1) -> _FakeParallel:
        grid = _FakeParallel(tp_size=tp_size, cp_size=cp_size, default_cp_rank=cp_rank)
        mpu.get_tensor_model_parallel_rank.side_effect = grid.tp_rank
        mpu.get_tensor_model_parallel_world_size.return_value = tp_size
        mpu.get_context_parallel_rank.side_effect = grid.cp_rank
        mpu.get_context_parallel_world_size.return_value = cp_size
        monkeypatch.setattr(logits_utils.dist, "all_reduce", grid.all_reduce)
        monkeypatch.setattr(cp_utils.dist, "all_gather", grid.all_gather)
        return grid

    setup()
    return setup


def _head_rows(n: int, k: int = 4, seed: int = 0):
    """Random packed head ids and signed residuals for ``n`` positions; the last position has no head."""
    generator = torch.Generator().manual_seed(seed)
    topk_ids = torch.stack([torch.randperm(VOCAB, generator=generator)[:k] for _ in range(n)])
    topk_ids[-1] = -1
    head_prob_residual = torch.rand(n, k, generator=generator) - 0.5
    head_prob_residual[-1] = 0.0
    return topk_ids, head_prob_residual


def _dense_head_logp(logits: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
    """Head log-probs from full-vocab logits with plain autograd; 0 where ``topk_ids`` is -1."""
    return logits.log_softmax(dim=-1).gather(-1, topk_ids.clamp_min(0)).masked_fill(topk_ids < 0, 0.0)


@pytest.mark.parametrize("tp_size", [1, 2, 4])
@pytest.mark.parametrize("row_chunk", [4096, 3])
def test_gather_logp_matches_dense_autograd(parallel, monkeypatch, tp_size, row_chunk):
    """Forward log-probs and logits gradient equal the dense reference, including duplicate and -1 ids."""
    monkeypatch.setattr(vpsc, "_ROW_CHUNK", row_chunk)
    tp = parallel(tp_size=tp_size)
    n = 7
    topk_ids, grad_weights = _head_rows(n)
    # Force column 0 to duplicate column 1 on row 0 so scatter_add_ accumulation is exercised.
    topk_ids[0, 0] = topk_ids[0, 1]
    logits = torch.randn(n, VOCAB, generator=torch.Generator().manual_seed(1))

    dense_logits = logits.clone().requires_grad_()
    dense_logp = _dense_head_logp(dense_logits, topk_ids)
    (dense_grad,) = torch.autograd.grad((grad_weights * dense_logp).sum(), dense_logits)

    shard_size = VOCAB // tp_size

    def on_rank(rank: int):
        shard = logits[:, rank * shard_size : (rank + 1) * shard_size].clone().requires_grad_()
        before = shard.detach().clone()
        train_logp = vpsc._VocabParallelGatherLogp.apply(shard, topk_ids)
        (grad,) = torch.autograd.grad((grad_weights * train_logp).sum(), shard)
        assert torch.equal(shard.detach(), before)  # logits are not modified
        return train_logp.detach(), grad

    results = tp.run(on_rank)
    for train_logp, _ in results:
        assert torch.allclose(train_logp, dense_logp.detach(), atol=1e-5)
    assert torch.allclose(torch.cat([grad for _, grad in results], dim=-1), dense_grad, atol=1e-5)
    assert not dense_grad[-1].any() and torch.isfinite(dense_grad).all()


@pytest.mark.parametrize("cp_partition_mode", ["zigzag", "contiguous"])
@pytest.mark.parametrize("cp_size", [1, 2])
def test_pack_response_to_cp_follows_the_target_layout(parallel, cp_partition_mode, cp_size):
    """Packed response tokens land where the packed targets hold the same tokens, on every CP rank."""
    tokens = [torch.arange(100, 111), torch.arange(200, 207), torch.arange(300, 305)]
    response_lengths = [6, 3, 4]
    total_lengths = [len(t) for t in tokens]
    sampled = torch.cat([t[len(t) - r :] for t, r in zip(tokens, response_lengths)])

    covered = 0
    for cp_rank in range(cp_size):
        parallel(cp_rank=cp_rank, cp_size=cp_size)
        packed_targets = cp_utils.prepare_packed_targets(tokens, cp_partition_mode)
        packed = cp_utils.pack_response_to_cp(
            sampled, total_lengths, response_lengths, -1, packed_targets.size(0), cp_partition_mode
        )
        assert packed.shape == packed_targets.shape
        assert torch.equal(packed[packed >= 0], packed_targets[packed >= 0])
        covered += int((packed >= 0).sum())
    assert covered == sum(response_lengths)


def _config(is_correction: bool, temperature: float = 1.0, cp_partition_mode: str = "zigzag"):
    return OmegaConf.create({
        "trainer": {"temperature": temperature},
        "megatron": {"model": {"cp_partition_mode": cp_partition_mode}},
        "data_sources": [{"completion_params": {}}, {"completion_params": {}}],
        "algorithm": {
            "score_centering": {"enable": True, "topk": 4},
            "is_correction": {
                "enable": is_correction, "action": "clip", "level": "token", "lower_bound": 0.5, "upper_bound": 2.0,
            },
        },
    })


def _batch(seed: int = 0):
    """Two Segment rows; the rollout recorded 6 top-k columns and score_centering.topk slices the leading 4."""
    generator = torch.Generator().manual_seed(seed)
    total_lengths, response_lengths = [9, 6], [5, 3]
    tokens = [torch.randint(0, VOCAB, (n,), generator=generator) for n in total_lengths]
    topk_ids, topk_log_probs, rollout_log_probs = [], [], []
    for row_tokens, response_len in zip(tokens, response_lengths):
        sampler = torch.randn(response_len, VOCAB, generator=generator).log_softmax(-1)
        values, ids = sampler.topk(6, dim=-1)
        ids[1], values[1] = -1, 0.0  # a non-LLM position (tool output)
        row_tokens[-response_len:] = ids[torch.arange(response_len), torch.arange(response_len) % 3].clamp_min(0)
        topk_ids.append(ids.to(torch.int32).numpy())
        topk_log_probs.append(values.numpy())
        rollout_log_probs.append(sampler.gather(-1, row_tokens[-response_len:].unsqueeze(-1)).squeeze(-1))
    return {
        "tokens": tokens,
        "total_lengths": total_lengths,
        "response_lengths": response_lengths,
        "ds_indices": [0, 1],
        "rollout_log_probs": rollout_log_probs,
        "rollout_topk_ids": topk_ids,
        "rollout_topk_log_probs": topk_log_probs,
    }


@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize(
    ("cp_size", "cp_partition_mode"),
    [(1, "zigzag"), (2, "zigzag"), (2, "contiguous")],
    ids=["cp1", "cp2-zigzag", "cp2-contiguous"],
)
@pytest.mark.parametrize("is_correction", [False, True])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_compute_vocab_parallel_centered_log_probs_matches_dense_oracle(
    parallel, tp_size, cp_size, cp_partition_mode, is_correction, temperature
):
    """End to end on one micro-batch: centered log-probs, token metrics, and gradients on every (TP, CP) rank."""
    grid = parallel(tp_size=tp_size, cp_size=cp_size)
    config, batch = _config(is_correction, temperature, cp_partition_mode), _batch()
    generator = torch.Generator().manual_seed(6)
    seq_logits = [torch.randn(total_len, VOCAB, generator=generator) for total_len in batch["total_lengths"]]

    sampled_tokens = torch.cat([t[-r:] for t, r in zip(batch["tokens"], batch["response_lengths"])])
    rollout_head_ids = torch.cat([torch.from_numpy(ids[:, :4]) for ids in batch["rollout_topk_ids"]]).long()
    rollout_head_log_probs = torch.cat([torch.from_numpy(v[:, :4]) for v in batch["rollout_topk_log_probs"]])
    rollout_log_probs = torch.cat(batch["rollout_log_probs"])
    assert (rollout_head_ids[1] == -1).all() and (rollout_head_ids[6] == -1).all()

    dense_seq_logits = [seq.clone().requires_grad_() for seq in seq_logits]
    dense_response_logits = torch.cat([
        seq[total_len - resp_len - 1 : total_len - 1]
        for seq, total_len, resp_len in zip(dense_seq_logits, batch["total_lengths"], batch["response_lengths"])
    ])
    train_all_log_probs = (dense_response_logits / temperature).log_softmax(-1)
    dense, dense_token_metrics = compute_centered_log_probs(
        is_weight_fn(config.algorithm.is_correction),
        train_head_log_probs=_dense_head_logp(train_all_log_probs, rollout_head_ids),
        rollout_head_log_probs=rollout_head_log_probs,
        train_log_probs=train_all_log_probs.gather(-1, sampled_tokens.unsqueeze(-1)).squeeze(-1),
        rollout_log_probs=rollout_log_probs,
        head_mask=rollout_head_ids >= 0,
    )
    dense_grads = list(torch.autograd.grad(dense.sum(), dense_seq_logits))

    expected_metric_names = {
        name for name in dense_token_metrics if is_correction or name not in _IS_ONLY_METRICS
    }
    shard_size = VOCAB // tp_size
    tail_pad = 3 if cp_size == 1 else 0  # exercise packed tail pad on logits/targets

    def on_rank(tp_rank: int, cp_rank: int):
        packed_logits, _ = cp_utils.slice_cp_packed(
            seq_logits, cp_partition_mode, pad_value=0.0, pad_multiplier=0
        )
        packed_targets = cp_utils.prepare_packed_targets(
            batch["tokens"], cp_partition_mode=cp_partition_mode, pad_multiplier=0
        )
        expected_packed_grad, _ = cp_utils.slice_cp_packed(
            dense_grads, cp_partition_mode, pad_value=0.0, pad_multiplier=0
        )
        if tail_pad:
            packed_logits = cp_utils._pad_seq_dim(packed_logits, tail_pad, 0.0)
            packed_targets = cp_utils._pad_seq_dim(packed_targets, tail_pad, 0)
            expected_packed_grad = cp_utils._pad_seq_dim(expected_packed_grad, tail_pad, 0.0)

        vocab_slice = slice(tp_rank * shard_size, (tp_rank + 1) * shard_size)
        shard = packed_logits[:, vocab_slice].unsqueeze(0).clone().requires_grad_()
        before = shard.detach().clone()
        centered_log_probs, token_metrics = vpsc.compute_vocab_parallel_centered_log_probs(
            config, batch, shard, packed_targets
        )
        (grad,) = torch.autograd.grad(torch.cat(centered_log_probs).sum(), shard)
        assert torch.equal(shard.detach(), before)  # logits are not modified
        assert [len(row) for row in centered_log_probs] == batch["response_lengths"]
        assert set(token_metrics) == expected_metric_names
        for name, rows in token_metrics.items():
            assert [len(row) for row in rows] == batch["response_lengths"], name
            assert not any(row.requires_grad for row in rows), name
            assert torch.allclose(torch.cat(rows), dense_token_metrics[name], atol=1e-5), name
        assert torch.allclose(torch.cat(centered_log_probs).detach(), dense.detach(), atol=1e-5)
        assert torch.allclose(grad[0], expected_packed_grad[:, vocab_slice], atol=1e-5)

    grid.run_grid(on_rank)
