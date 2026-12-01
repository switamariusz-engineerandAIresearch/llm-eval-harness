import pytest

from evalharness.pricing import estimate_cost_usd
from evalharness.summary import mean, percentile, summarize


def test_percentile_interpolates_linearly():
    values = [10.0, 20.0, 30.0, 40.0]
    assert percentile(values, 0) == 10.0
    assert percentile(values, 50) == 25.0
    assert percentile(values, 95) == pytest.approx(38.5)
    assert percentile(values, 100) == 40.0


def test_percentile_of_one_value_is_that_value():
    assert percentile([7.0], 95) == 7.0


def test_percentile_rejects_empty_and_out_of_range():
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1.0], 101)
    with pytest.raises(ValueError):
        mean([])


def test_summary_table_aggregates_quality_latency_tokens_and_estimated_cost():
    records = [_record(index) for index in range(4)]
    rows = summarize(records)
    assert len(rows) == 1
    row = rows[0]
    assert row["variant"] == "baseline"
    assert row["n_cases"] == 4
    assert row["quality_mean"] == pytest.approx(0.625)
    assert row["exact_match_rate"] == pytest.approx(0.5)
    assert row["rubric_pass_rate"] == pytest.approx(0.75)
    assert row["latency_mean_ms"] == pytest.approx(25.0)
    assert row["latency_p50_ms"] == pytest.approx(25.0)
    assert row["latency_p95_ms"] == pytest.approx(38.5)
    assert row["prompt_tokens_sum"] == 20
    assert row["completion_tokens_sum"] == 10
    assert row["total_tokens_sum"] == 30
    assert row["prompt_tokens_mean"] == pytest.approx(5.0)
    assert row["completion_tokens_mean"] == pytest.approx(2.5)
    assert row["cost_estimated_usd"] == pytest.approx(estimate_cost_usd(20, 10))
    assert row["cost_is_estimated"] is True


def test_price_table_is_linear_in_token_counts():
    assert estimate_cost_usd(50, 10) == pytest.approx(50 * 0.15 / 1_000_000 + 10 * 0.60 / 1_000_000)
    with pytest.raises(ValueError):
        estimate_cost_usd(-1, 0)


def test_summary_keeps_variant_order():
    records = [
        _record(0, variant="baseline"),
        _record(1, variant="improved"),
        _record(2, variant="baseline"),
    ]
    assert [row["variant"] for row in summarize(records)] == ["baseline", "improved"]


def _record(index: int, variant: str = "baseline") -> dict:
    qualities = [1.0, 0.5, 1.0, 0.0]
    exact = [True, False, True, False]
    rubric = [True, True, True, False]
    return {
        "run_id": "run-1",
        "created_at": "2026-11-30T00:00:00Z",
        "backend": "policy",
        "model": "local-deterministic-policy",
        "variant": variant,
        "quality_score": qualities[index % 4],
        "exact_match": exact[index % 4],
        "rubric_pass": rubric[index % 4],
        "latency_ms": 10.0 * ((index % 4) + 1),
        "prompt_tokens": 5,
        "completion_tokens": (index % 4) + 1,
    }
