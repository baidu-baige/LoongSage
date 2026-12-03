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
        "parser_metric_unknown_sum": 0,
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


def test_reduce_counts_unknown_specs_and_keeps_valid_metrics(caplog):
    out = reduce_metadata_metrics({
        "sum,total/bad_a": [1, 2, 3],
        "mean,unknown/bad_b": [0.5],
        "mean,sum/good": [2, 4],
    })
    assert out == {
        "good_mean": 3.0,
        "good_sum": 6,
        "parser_metric_unknown_sum": 2,
    }
    assert type(out["parser_metric_unknown_sum"]) is int
    assert "metric/sum,total/bad_a" in caplog.text
    assert "metric/mean,unknown/bad_b" in caplog.text


def test_reduce_reports_unknown_spec_when_all_metrics_invalid():
    assert reduce_metadata_metrics({"sum,total/bad": [1, 2]}) == {
        "parser_metric_unknown_sum": 1,
    }


@pytest.mark.parametrize("values_by_spec", [
    {},
    {"sum,total/empty": []},
    {"sum/good": [1]},
    {"foo/legacy": [1]},
])
def test_reduce_parse_error_counter_resets_per_scope(values_by_spec):
    failed = reduce_metadata_metrics({"sum,total/bad": [1]})
    assert failed["parser_metric_unknown_sum"] == 1
    out = reduce_metadata_metrics(values_by_spec)
    assert out["parser_metric_unknown_sum"] == 0
    assert type(out["parser_metric_unknown_sum"]) is int


def test_reduce_reserves_parser_error_metric_name():
    out = reduce_metadata_metrics({"sum/parser_metric_unknown": [999]})
    assert out["parser_metric_unknown_sum"] == 0
    assert type(out["parser_metric_unknown_sum"]) is int


def test_accumulate_metadata_metrics_keeps_original_counter_names():
    from coda.utils.eval_utils import accumulate_metadata_metrics, summarize_metadata_metrics

    extra, counters = {}, {}
    for expected in [1, 2, 3]:
        accumulate_metadata_metrics(extra, counters, {
            "metric/sum/swe_submitted": 1,
            "metric/mean/ratio": 0.5,
        })
        assert counters["metric/sum/swe_submitted"] == expected
        assert type(counters["metric/sum/swe_submitted"]) is int
    assert extra == {"mean/ratio": [0.5, 0.5, 0.5]}
    before = dict(counters)
    for _ in range(2):
        assert summarize_metadata_metrics(extra, counters) == {
            "ratio_mean": 0.5,
            "swe_submitted_sum": 3,
            "parser_metric_unknown_sum": 0,
        }
        assert counters == before


def test_accumulated_counters_preserve_generic_sums_and_parse_errors():
    from coda.utils.eval_utils import accumulate_metadata_metrics, summarize_metadata_metrics

    extra, counters = {}, {}
    for count in [2**60 + 1, 1]:
        accumulate_metadata_metrics(extra, counters, {
            "metric/sum/swe_format_errors": count,
            "metric/sum/fractional": 0.25,
            "metric/sum,total/bad": 1,
        })
    out = summarize_metadata_metrics(extra, counters)
    assert out == {
        "swe_format_errors_sum": 2**60 + 2,
        "fractional_sum": 0.5,
        "parser_metric_unknown_sum": 1,
    }
    assert type(out["swe_format_errors_sum"]) is int
    assert "sum/swe_format_errors" not in extra


@pytest.mark.parametrize("metadata", [None, {}, {"reason": "not_a_metric"}])
def test_accumulate_metadata_metrics_does_not_invent_counter_values(metadata):
    from coda.utils.eval_utils import accumulate_metadata_metrics

    extra, counters = {}, {}
    accumulate_metadata_metrics(extra, counters, metadata)
    assert extra == {}
    assert counters == {}
