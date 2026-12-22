"""Unit tests for R2E-Gym trajectory metrics (issue #83)."""

import json

from omegaconf import OmegaConf

from coda.reward.functions.r2e_gym import R2EGymReward

_SUMMARY = """
=========================== short test summary info ============================
PASSED test_mod.py::Foo.test_a
FAILED test_mod.py::Foo.test_b
ERROR test_mod.py::Foo.test_c
"""


def _reward(monkeypatch, *, expected: dict, rc: int, stdout: str, restore: tuple[bool, str] | None = None):
    from coda.reward.functions import r2e_gym

    reward_fn = R2EGymReward(OmegaConf.create({}))

    class _Exec(r2e_gym._SandboxExecutor):
        def __init__(self, *args, **kwargs) -> None:
            pass

        def run(self, cmd):
            return rc, stdout, ""

        def restore_r2e_assets(self, digest):
            return restore if restore is not None else (True, "CODA_R2E_ASSETS_RESTORED")

    monkeypatch.setattr(r2e_gym, "_SandboxExecutor", _Exec)
    context = {
        "instance_id": "inst-1",
        "expected_output_json": json.dumps(expected),
        "sandbox_client": object(),
        "sandbox_id": "sbx",
        "repo_path": "/testbed",
        "_coda_r2e_asset_sha256": "a" * 64,
    }
    return reward_fn([], "", context)


def test_pass_ratio_is_matched_over_expected(monkeypatch):
    reward = _reward(
        monkeypatch,
        expected={"Foo.test_a": "PASSED", "Foo.test_b": "PASSED", "Foo.test_c": "ERROR"},
        rc=1,
        stdout=_SUMMARY,
    )

    # test_b expected PASSED but parsed FAILED → 2/3. Binary reward stays 0.
    assert reward.final_reward == 0.0
    assert reward.extra_info["matched"] == 2
    assert reward.extra_info["metric/mean/r2e_test_pass_ratio"] == 2 / 3
    assert reward.extra_info["metric/sum/r2e_assets_modified"] == 0
    assert type(reward.extra_info["metric/sum/r2e_assets_modified"]) is int


def test_full_match_is_ratio_one_and_assets_clean(monkeypatch):
    summary = """
=========================== short test summary info ============================
PASSED test_mod.py::Foo.test_a
"""
    reward = _reward(
        monkeypatch,
        expected={"Foo.test_a": "PASSED"},
        rc=0,
        stdout=summary,
    )

    assert reward.final_reward == 1.0
    assert reward.extra_info["metric/mean/r2e_test_pass_ratio"] == 1.0
    assert reward.extra_info["metric/sum/r2e_assets_modified"] == 0
    assert type(reward.extra_info["metric/sum/r2e_assets_modified"]) is int


def test_modified_assets_report_zero_ratio_and_the_flag(monkeypatch):
    reward = _reward(
        monkeypatch,
        expected={"Foo.test_a": "PASSED", "Foo.test_b": "PASSED"},
        rc=0,
        stdout=_SUMMARY,
        restore=(False, "digest mismatch"),
    )

    assert reward.final_reward == 0.0
    assert reward.extra_info["reason"] == "evaluation_assets_modified"
    assert reward.extra_info["metric/mean/r2e_test_pass_ratio"] == 0.0
    assert reward.extra_info["metric/sum/r2e_assets_modified"] == 1
    assert type(reward.extra_info["metric/sum/r2e_assets_modified"]) is int


def test_empty_expected_ratio_matches_reward(monkeypatch):
    """No expected entries scores 1.0; the ratio must agree instead of reporting 0."""
    reward = _reward(monkeypatch, expected={}, rc=0, stdout="")

    assert reward.final_reward == 1.0
    assert reward.extra_info["metric/mean/r2e_test_pass_ratio"] == 1.0


def test_parse_pytest_log_matches_leading_status_and_requires_double_colon():
    from coda.reward.functions.r2e_gym import _parse_pytest_log

    log = """
=========================== short test summary info ============================
FAILED test_mod.py::Foo.test_b - AssertionError: expected PASSED
ERROR test_mod.py - collection error without double colon
PASSED no_double_colon_here
PASSED test_mod.py::Foo.test_a - ok
"""
    parsed = _parse_pytest_log(log)
    assert parsed == {
        "Foo.test_b": "FAILED",
        "Foo.test_a": "PASSED",
    }
