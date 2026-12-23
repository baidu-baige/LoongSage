"""Unit tests for the pluggable window policies.

Run: python -m pytest tests/ut/controller/test_sliding_window_strategy.py -v
"""
from omegaconf import OmegaConf

from coda.controller import list_sliding_window_strategies
from coda.controller.rollout_sampler import (
    NoWindowPolicy,
    WindowGatedPolicy,
    WindowedFifoPolicy,
    create_strategy,
)
from coda.controller.rollout_sampler import StalenessGuard, View, WindowPolicy


def _make_config(window_size=5, stale_steps=0.0, sliding_window="no-window"):
    """Create an OmegaConf config for policy tests."""
    return OmegaConf.create({
        "data_sources": [{"num_prompts_per_step": window_size}],
        "fully_async": {
            "stale_steps": stale_steps,
            "sliding_window": sliding_window,
        },
    })


def _view(**overrides):
    """A neutral View; tests override only the fields they exercise."""
    values = dict(
        capacity=5,
        remaining=5,
        in_flight=0,
        ready=0,
        pulled=0,
        untrained=0,
        min_uncollected_seq=None,
        next_seq=0,
    )
    values.update(overrides)
    return View(**values)


class TestBasePolicy:
    def test_default_may_collect_collects_everything(self):
        s = WindowPolicy(_make_config())
        assert s.may_collect(_view(), seq=0) is True

    def test_capacity_uses_stale_steps(self):
        s = WindowPolicy(_make_config(window_size=5, stale_steps=1.0))
        assert s.capacity == 10
        assert s.batch_size == 5


class TestNoWindowPolicy:
    """Capacity only."""

    def test_full_capacity_when_idle(self):
        s = NoWindowPolicy(_make_config(window_size=5))
        assert s.max_dispatch(_view()) == 5

    def test_discounts_in_flight_ready_and_pulled(self):
        s = NoWindowPolicy(_make_config(window_size=5))
        assert s.max_dispatch(_view(in_flight=2)) == 3
        assert s.max_dispatch(_view(in_flight=2, ready=1)) == 2
        assert s.max_dispatch(_view(in_flight=2, ready=1, pulled=2)) == 0

    def test_never_negative(self):
        s = NoWindowPolicy(_make_config(window_size=2))
        assert s.max_dispatch(_view(in_flight=5, capacity=2)) == 0

    def test_stale_steps_expands_capacity(self):
        s = NoWindowPolicy(_make_config(window_size=5, stale_steps=1.0))
        assert s.max_dispatch(_view(capacity=10)) == 10


class TestWindowGatedPolicy:
    """Capacity plus a dispatch window on the sequence spread."""

    def test_window_allows_up_to_capacity_when_the_anchor_is_old(self):
        s = WindowGatedPolicy(_make_config(window_size=4, stale_steps=1.0))
        # capacity 8, anchor 10, next_seq 12 -> window allows 6, capacity allows 8
        assert s.max_dispatch(_view(capacity=8, min_uncollected_seq=10,
                                    next_seq=12)) == 6

    def test_window_closes_when_dispatch_runs_ahead_of_a_slow_group(self):
        s = WindowGatedPolicy(_make_config(window_size=4, stale_steps=1.0))
        # capacity 8, anchor 10, next_seq 18 -> window term is 0
        assert s.max_dispatch(_view(capacity=8, min_uncollected_seq=10,
                                    next_seq=18)) == 0

    def test_empty_anchor_uses_next_seq(self):
        s = WindowGatedPolicy(_make_config(window_size=4, stale_steps=1.0))
        assert s.max_dispatch(_view(capacity=8, min_uncollected_seq=None,
                                    next_seq=0)) == 8

    def test_window_blocks_even_when_capacity_would_allow(self):
        s = WindowGatedPolicy(_make_config(window_size=4, stale_steps=1.0))
        # capacity leaves 2 slots, but next_seq=10 is already 10 past the anchor (W=8).
        assert s.max_dispatch(_view(capacity=8, in_flight=6,
                                    min_uncollected_seq=0, next_seq=10)) == 0


class TestWindowedFifoPolicy:
    """Collection limited to the oldest B sequence numbers."""

    def test_dispatch_is_capacity_only(self):
        s = WindowedFifoPolicy(_make_config(window_size=4))
        assert s.max_dispatch(_view(capacity=4, min_uncollected_seq=99,
                                    next_seq=200)) == 4

    def test_collect_within_window(self):
        s = WindowedFifoPolicy(_make_config(window_size=4))
        v = _view(min_uncollected_seq=10, next_seq=20)
        assert s.may_collect(v, seq=10) is True
        assert s.may_collect(v, seq=13) is True

    def test_hold_outside_window(self):
        s = WindowedFifoPolicy(_make_config(window_size=4))
        v = _view(min_uncollected_seq=10, next_seq=20)
        assert s.may_collect(v, seq=14) is False

    def test_collect_everything_when_no_anchor(self):
        s = WindowedFifoPolicy(_make_config(window_size=4))
        assert s.may_collect(_view(min_uncollected_seq=None), seq=7) is True


class TestCreateStrategy:
    def test_creates_every_registered_policy(self):
        for name in list_sliding_window_strategies():
            s = create_strategy(_make_config(sliding_window=name))
            assert isinstance(s, WindowPolicy)
            assert isinstance(s.max_dispatch(_view()), int)

    def test_unknown_name_raises(self):
        try:
            create_strategy(_make_config(sliding_window="nope"))
        except ValueError as exc:
            assert "Unknown sliding_window strategy" in str(exc)
        else:
            raise AssertionError("expected ValueError")

    def test_three_builtin_names_are_registered(self):
        names = set(list_sliding_window_strategies())
        assert {"no-window", "window-gated", "windowed-fifo"} <= names


class TestDropReleases:
    """What ``StalenessGuard.drop`` frees for each policy."""

    def _guard(self, sliding_window, names="abcd"):
        config = _make_config(window_size=2, stale_steps=1, sliding_window=sliding_window)
        guard = StalenessGuard(batch_size=2, stale_steps=1, capacity=4, is_stopped=lambda: False)
        guard.start_step(0)
        for name in names:
            guard.admit(name)  # sequence numbers 0.., in this order
        return create_strategy(config), guard

    def test_windowed_fifo_drop_of_the_oldest_group_moves_the_collection_window(self):
        """Dropping a group lets the next finished group be collected."""
        policy, s = self._guard("windowed-fifo")

        assert s.may_collect(policy, "a") and s.may_collect(policy, "b")
        assert not s.may_collect(policy, "c") and not s.may_collect(policy, "d")

        s.drop("a")

        assert s.may_collect(policy, "c")
        assert not s.may_collect(policy, "d")
        assert s.view().untrained == 3

    def test_window_gated_drop_frees_capacity_but_sequence_numbers_are_not_reused(self):
        """Dropping frees a capacity slot; the dispatch window does not move."""
        policy, s = self._guard("window-gated", names="abc")  # window = capacity = 4
        s.mark_ready("b", group="b")
        s.mark_ready("c", group="c")
        # window: oldest unfinished a (0) + 4 - next sequence 3 = 1; capacity room: 4 - 1 - 2 = 1
        assert policy.max_dispatch(s.view()) == 1

        s.drop("b")

        assert policy.max_dispatch(s.view()) == 1  # capacity room is 2 now, the window still allows 1

        s.admit("d")

        assert policy.max_dispatch(s.view()) == 0  # capacity room is still 2, the window is closed

    def test_window_gated_drop_of_the_oldest_unfinished_group_moves_the_window(self):
        """Dropping the oldest unfinished group reopens the window."""
        policy, s = self._guard("window-gated")
        s.mark_ready("b", group="b")
        s.mark_ready("c", group="c")
        assert policy.max_dispatch(s.view()) == 0  # window: 0 + 4 - 4; capacity room: 4 - 2 - 2

        s.drop("a")

        assert policy.max_dispatch(s.view()) == 1  # window: 3 + 4 - 4 = 3; capacity room: 4 - 1 - 2
