"""Unit tests for the staleness-bounded scheduler (fully-async).

The scheduler owns one invariant: a group admitted at version v may not be trained later
than v + stale_steps, and admission/selection never use up a slot another group still needs.
"""
import pytest

from coda.controller.rollout_sampler import (
    StalenessGuard,
    StalenessInfeasible,
    WindowPolicy,
)


def _make(stale_steps, batch_size=4):
    return StalenessGuard(batch_size=batch_size, stale_steps=stale_steps,
                          capacity=batch_size * (1 + stale_steps),
                          is_stopped=lambda: False)


_BASE = {"p": 0, "old": 100, "new": 200, "keep": 300, "gone": 400, "a": 500, "b": 600, "q": 700}


def _pid(name):
    """Real prompt id for a short test name such as ``old0``; names keep their order."""
    letters = name.rstrip("0123456789")
    return f"epoch0_step0_ds0_prompt{_BASE[letters] + int(name[len(letters):])}"


def _admit(s, prefix, count):
    """Admit groups that start generating at once, so their first token is the current version."""
    for i in range(count):
        s.admit(_pid(f"{prefix}{i}"))
        s.note_first_version(_pid(f"{prefix}{i}"), s._now_version)


def _admit_queued(s, prefix, count):
    """Admit groups whose requests have not generated a token yet."""
    for i in range(count):
        s.admit(_pid(f"{prefix}{i}"))


class _FixedPolicy(WindowPolicy):
    """A policy that always wants ``n`` more groups in flight."""

    def __init__(self, n):
        self.n = n

    def max_dispatch(self, view):
        return self.n


def test_dispatch_budget_stops_at_the_staleness_bound():
    """With stale_steps=1 at most (1 + stale_steps) * B groups may be untrained at the start of a step."""
    s = _make(stale_steps=1)
    s.start_step(0)

    assert s.dispatch_budget(_FixedPolicy(10 ** 6)) == 8
    _admit(s, "p", 7)
    assert s.dispatch_budget(_FixedPolicy(10 ** 6)) == 1


def test_dispatch_budget_is_capped_by_the_policy():
    s = _make(stale_steps=1)
    s.start_step(0)

    assert s.dispatch_budget(_FixedPolicy(2)) == 2


def test_admitting_a_restored_group_keeps_its_entry():
    """A group dispatched again keeps the train-by version of its first admission."""
    s = _make(stale_steps=1)
    s.start_step(0)
    _admit(s, "p", 3)
    s.start_step(5)  # it was put back and is dispatched again in a later step

    s.admit(_pid("p1"))

    assert s.view().untrained == 3
    assert s.train_by_of(_pid("p1")) == 1


def test_take_batch_marks_pulled_and_uses_up_positions():
    s = _make(stale_steps=1)
    s.start_step(0)
    _admit(s, "p", 8)
    for i in range(4):
        s.mark_ready(_pid(f"p{i}"), group=i)

    assert s.take_batch(2, timeout=0.2) == [0, 1]

    assert s.size == 2
    assert s.view().pulled == 2
    assert s.view().remaining == 2
    assert s.view().untrained == 6

    assert s.take_batch(2, timeout=0.2) == [2, 3]
    assert s.view().remaining == 0
    assert s.view().pulled == 4

    s.mark_trained([_pid(f"p{i}") for i in range(4)])
    assert s.view().pulled == 0


def test_take_batch_waits_until_enough_groups_are_ready():
    s = _make(stale_steps=1)
    s.start_step(0)
    _admit(s, "p", 4)
    s.mark_ready(_pid("p0"), group=0)

    assert s.take_batch(4, timeout=0.1) == []
    for i in (1, 2, 3):
        s.mark_ready(_pid(f"p{i}"), group=i)
    assert s.take_batch(4, timeout=0.2) == [0, 1, 2, 3]


def test_skip_allowed_while_later_slots_remain():
    """Slow old groups may be skipped as long as they still fit before their train-by version."""
    s = _make(stale_steps=2)
    s.start_step(0)
    _admit(s, "old", 4)  # train_by 2
    s.start_step(1)
    _admit(s, "new", 4)  # train_by 3
    for i in range(4):
        s.mark_ready(_pid(f"new{i}"), group=_pid(f"new{i}"))

    groups = s.take_batch(4, timeout=0.2)

    assert groups == [_pid(f"new{i}") for i in range(4)]


def test_take_prefers_earliest_train_by():
    s = _make(stale_steps=2)
    s.start_step(0)
    _admit(s, "old", 2)  # train_by 2
    s.start_step(1)
    _admit(s, "new", 2)  # train_by 3
    for name in ("new0", "new1", "old0", "old1"):
        s.mark_ready(_pid(name), group=name)
    s.start_step(2)

    assert s.take_batch(2, timeout=0.2) == ["old0", "old1"]


def test_train_by_passed_raises():
    s = _make(stale_steps=0)
    s.start_step(0)
    _admit(s, "p", 1)
    s.mark_ready(_pid("p0"), group=0)
    s.start_step(1)

    with pytest.raises(StalenessInfeasible, match="train_by"):
        s.take_batch(1, timeout=0.2)


def test_overcommitted_slots_raise_instead_of_waiting():
    """Groups admitted beyond the bound cannot all fit: fail with the cause, do not wait."""
    s = _make(stale_steps=1)
    s.start_step(0)
    _admit(s, "p", 2)
    s.mark_ready(_pid("p0"), group=0)
    s.mark_ready(_pid("p1"), group=1)
    assert s.take_batch(2, timeout=0.2) == [0, 1]  # two positions left in this step
    _admit(s, "old", 8)  # due next step: the 2 + 4 remaining slots cannot hold them

    with pytest.raises(StalenessInfeasible, match="more untrained groups"):
        s.take_batch(2, timeout=0.1)


def test_take_batch_without_overcommit_does_not_raise():
    s = _make(stale_steps=1)
    s.start_step(0)
    _admit(s, "p", 8)
    for i in range(4):
        s.mark_ready(_pid(f"p{i}"), group=i)

    assert s.take_batch(4, timeout=0.2) == [0, 1, 2, 3]


def test_dropping_other_groups_leaves_a_pending_group_untouched():
    s = _make(stale_steps=1)
    s.start_step(0)
    _admit(s, "keep", 1)
    _admit(s, "gone", 3)

    for i in range(3):
        s.drop(_pid(f"gone{i}"))

    assert s.view().untrained == 1
    assert s.train_by_of(_pid("keep0")) == 1
    assert s.dispatch_budget(_FixedPolicy(10 ** 6)) == 7  # 4 positions now + 4 next step - 1 untrained


def test_drop_frees_capacity():
    s = _make(stale_steps=0)
    s.start_step(0)
    _admit(s, "p", 4)
    assert s.dispatch_budget(_FixedPolicy(10 ** 6)) == 0

    s.drop(_pid("p0"))

    assert s.dispatch_budget(_FixedPolicy(10 ** 6)) == 1


def test_snapshot_ready_is_ordered_and_non_destructive():
    s = _make(stale_steps=1)
    s.start_step(0)
    _admit(s, "a", 2)
    s.start_step(1)
    _admit(s, "b", 2)
    for name in ("b0", "a0", "b1", "a1"):
        s.mark_ready(_pid(name), group=name)

    assert s.snapshot_ready() == ["a0", "a1", "b0", "b1"]
    assert s.size == 4



def test_group_without_a_first_token_has_its_deadline_moved_with_the_step():
    """A group that has not generated yet cannot be stale: its deadline follows the step."""
    s = _make(stale_steps=1)
    s.start_step(0)
    _admit_queued(s, "q", 1)
    assert s.train_by_of(_pid("q0")) == 1

    s.start_step(1)
    assert s.train_by_of(_pid("q0")) == 2
    s.start_step(2)
    assert s.train_by_of(_pid("q0")) == 3


def test_first_token_fixes_the_deadline():
    """Once the first token exists the deadline is its version plus stale_steps, for good."""
    s = _make(stale_steps=1)
    s.start_step(0)
    _admit_queued(s, "q", 1)
    s.start_step(1)

    s.note_first_version(_pid("q0"), 1)

    assert s.train_by_of(_pid("q0")) == 2
    s.start_step(2)
    assert s.train_by_of(_pid("q0")) == 2


def test_first_token_correction_never_brings_a_deadline_forward():
    """A group may start later than it was admitted, never earlier; the first call counts."""
    s = _make(stale_steps=1)
    s.start_step(0)
    _admit_queued(s, "q", 1)

    s.note_first_version(_pid("q0"), 0)
    s.note_first_version(_pid("q0"), 3)

    assert s.train_by_of(_pid("q0")) == 1


def test_first_version_of_a_group_outside_the_ledger_is_ignored():
    s = _make(stale_steps=1)
    s.start_step(0)
    s.note_first_version(_pid("gone0"), 0)  # already trained or dropped: nothing to correct


def test_queued_group_is_due_the_step_it_must_be_trained_in():
    """With stale_steps=0 a queued group owes a batch as soon as the next step begins."""
    s = _make(stale_steps=0)
    s.start_step(0)
    _admit_queued(s, "q", 4)
    s.start_step(1)

    assert [s.train_by_of(_pid(f"q{i}")) for i in range(4)] == [1, 1, 1, 1]
    assert len(s.take_batch(4, timeout=0.2)) == 0  # nothing is ready: wait rather than overcommit
