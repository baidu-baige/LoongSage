import pytest

from coda.utils.eval_utils import _parse_metric_spec, metadata_metrics, reduce_metadata_metrics


@pytest.mark.parametrize("spec, expected", [
    ("x", ("x", ["mean"])),
    ("sum/x", ("x", ["sum"])),
    ("mean,sum/x", ("x", ["mean", "sum"])),
    ("sum,sum/x", ("x", ["sum"])),
    ("foo/x", ("foo/x", ["mean"])),
])
def test_parse_metric_spec(spec, expected):
    assert _parse_metric_spec(spec) == expected


def test_parse_metric_spec_rejects_mixed_unknown():
    with pytest.raises(ValueError, match="unknown reduction"):
        _parse_metric_spec("sum,total/x")


def test_reduce_sum_counts_flags_across_trajectories():
    out = reduce_metadata_metrics({
        "sum/swe_submitted": [1, 0, 1, 1],
        "mean,sum/swe_format_errors": [2, 0, 1, 1],
    })
    assert out == {
        "swe_submitted_sum": 3,
        "swe_format_errors_mean": 1.0,
        "swe_format_errors_sum": 4,
    }
    assert type(out["swe_submitted_sum"]) is int
    assert type(out["swe_format_errors_sum"]) is int
    assert type(out["swe_format_errors_mean"]) is float


def test_metadata_metrics_preserves_numeric_types():
    count = 2**60 + 1
    out = metadata_metrics({
        "metric/sum/count": count,
        "metric/mean/ratio": 0.25,
        "metric/sum/not_numeric": "3",
        "reason": "not_a_metric",
    })
    assert out == {"sum/count": count, "mean/ratio": 0.25}
    assert type(out["sum/count"]) is int
    assert type(out["mean/ratio"]) is float


def test_reduce_sum_preserves_large_integer_precision():
    count = 2**60 + 1
    out = reduce_metadata_metrics({"sum/count": [count, 1]})
    assert out["count_sum"] == count + 1
    assert type(out["count_sum"]) is int


@pytest.mark.parametrize("values", [[0.25, 0.5], [1, 0.25]])
def test_reduce_float_sum_does_not_truncate(values):
    out = reduce_metadata_metrics({"sum/value": values})
    assert out["value_sum"] == sum(values)
    assert type(out["value_sum"]) is float


@pytest.mark.parametrize("reduction", ["mean", "min", "max"])
def test_non_sum_reductions_remain_float(reduction):
    out = reduce_metadata_metrics({f"{reduction}/count": [1, 3]})
    assert type(out[f"count_{reduction}"]) is float


def test_reduce_skips_invalid_specs_without_emitting_a_diagnostic(caplog):
    out = reduce_metadata_metrics({
        "sum,total/bad_a": [1, 2, 3],
        "mean,unknown/bad_b": [0.5],
        "mean,sum/good": [2, 4],
    })
    assert out == {"good_mean": 3.0, "good_sum": 6}
    assert "metric/sum,total/bad_a" in caplog.text
    assert "metric/mean,unknown/bad_b" in caplog.text


def test_reduce_reports_unknown_spec_when_all_metrics_invalid():
    assert reduce_metadata_metrics({"sum,total/bad": [1, 2]}) == {}


def test_reduce_does_not_reserve_parser_metric_unknown_name():
    out = reduce_metadata_metrics({"sum/parser_metric_unknown": [999]})
    assert out == {"parser_metric_unknown_sum": 999}
