from evalharness.persistence import persist_run, read_summary_csv
from evalharness.regression import Thresholds, compare_summaries
from evalharness.cli import main


def _row(variant: str, quality: float, latency: float, cost: float) -> dict:
    return {
        "variant": variant,
        "quality_mean": quality,
        "latency_mean_ms": latency,
        "cost_estimated_usd": cost,
    }


def test_within_thresholds_passes():
    previous = [_row("baseline", 0.80, 100.0, 0.010)]
    current = [_row("baseline", 0.76, 120.0, 0.012)]
    report = compare_summaries(previous, current, Thresholds(0.05, 0.25, 0.25))
    assert report.ok


def test_quality_drop_past_threshold_fails():
    previous = [_row("baseline", 0.80, 100.0, 0.010), _row("improved", 0.50, 100.0, 0.020)]
    current = [_row("baseline", 0.74, 100.0, 0.010), _row("improved", 0.50, 100.0, 0.020)]
    report = compare_summaries(previous, current, Thresholds(0.05, 0.25, 0.25))
    assert not report.ok
    assert [failure.metric for failure in report.failures] == ["quality_mean"]
    assert report.failures[0].variant == "baseline"


def test_quality_drop_equal_to_threshold_passes():
    previous = [_row("baseline", 0.80, 100.0, 0.010)]
    current = [_row("baseline", 0.75, 100.0, 0.010)]
    report = compare_summaries(previous, current, Thresholds(0.05, 0.25, 0.25))
    assert report.ok


def test_latency_rise_past_threshold_fails():
    previous = [_row("improved", 0.50, 100.0, 0.010)]
    current = [_row("improved", 0.50, 126.0, 0.010)]
    report = compare_summaries(previous, current, Thresholds(0.05, 0.25, 0.25))
    assert not report.ok
    assert report.failures[0].metric == "latency_mean_ms"


def test_cost_rise_past_threshold_fails():
    previous = [_row("improved", 0.50, 100.0, 0.010)]
    current = [_row("improved", 0.50, 100.0, 0.020)]
    report = compare_summaries(previous, current, Thresholds(0.05, 0.25, 0.25))
    assert not report.ok
    assert report.failures[0].metric == "cost_estimated_usd"


def test_rise_from_zero_fails():
    previous = [_row("baseline", 1.0, 0.0, 0.0)]
    current = [_row("baseline", 1.0, 1.0, 0.0)]
    report = compare_summaries(previous, current, Thresholds(0.05, 0.25, 0.25))
    assert not report.ok
    assert report.failures[0].metric == "latency_mean_ms"


def test_missing_variant_fails():
    previous = [_row("baseline", 1.0, 10.0, 0.01), _row("improved", 0.5, 10.0, 0.02)]
    current = [_row("baseline", 1.0, 10.0, 0.01)]
    report = compare_summaries(previous, current)
    assert not report.ok
    assert report.failures[0].metric == "presence"
    assert report.failures[0].variant == "improved"


def test_cli_regress_reads_summary_csv_and_returns_status(tmp_path):
    previous = tmp_path / "previous.csv"
    current = tmp_path / "current.csv"
    _write(previous, [_stored("baseline", "0.9000000000", "10.000000", "0.001000000000")])
    _write(current, [_stored("baseline", "0.7000000000", "10.000000", "0.001000000000")])
    loaded_previous = read_summary_csv(previous)
    loaded_current = read_summary_csv(current)
    assert compare_summaries(loaded_previous, loaded_current).ok is False
    status = main(
        [
            "regress",
            "--previous",
            str(previous),
            "--current",
            str(current),
            "--max-quality-drop",
            "0.05",
        ]
    )
    assert status == 1
    assert main(
        [
            "regress",
            "--previous",
            str(previous),
            "--current",
            str(previous),
        ]
    ) == 0


def _stored(variant: str, quality: str, latency: str, cost: str) -> dict:
    return {
        "run_id": "run",
        "created_at": "2026-11-30T00:00:00Z",
        "backend": "policy",
        "model": "local-deterministic-policy",
        "variant": variant,
        "n_cases": 1,
        "quality_mean": quality,
        "exact_match_rate": quality,
        "rubric_pass_rate": quality,
        "latency_mean_ms": latency,
        "latency_p50_ms": latency,
        "latency_p95_ms": latency,
        "prompt_tokens_sum": 10,
        "completion_tokens_sum": 2,
        "total_tokens_sum": 12,
        "prompt_tokens_mean": "10.000000",
        "completion_tokens_mean": "2.000000",
        "cost_estimated_usd": cost,
        "cost_is_estimated": "true",
    }


def _write(path, rows):
    # Persist through the same writer the runner uses, via a tiny adapter.
    from evalharness.summary import SUMMARY_FIELDS
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SUMMARY_FIELDS))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def test_compare_uses_persisted_summary_numbers(tmp_path):
    records = [
        {
            "run_id": "old",
            "created_at": "2026-11-30T00:00:00Z",
            "backend": "policy",
            "model": "local-deterministic-policy",
            "variant": "baseline",
            "case_id": "arith-01",
            "question": "What is 12 + 7?",
            "expected": "19",
            "prompt": "Question: What is 12 + 7?",
            "output": "19",
            "quality_score": 1.0,
            "exact_match": True,
            "rubric_pass": True,
            "latency_ms": 10.0,
            "prompt_tokens": 4,
            "completion_tokens": 1,
            "total_tokens": 5,
            "cost_estimated_usd": 0.0,
            "cost_is_estimated": True,
            "price_table_id": "reference-mini-chat-2025-11",
            "tokenizer": "regex",
        }
    ]
    from evalharness.summary import summarize

    rows = summarize(records)
    previous = persist_run(tmp_path / "previous", records, rows, {"run_id": "old"})
    worse_records = [{**records[0], "run_id": "new", "quality_score": 0.0, "exact_match": False, "rubric_pass": False}]
    worse_rows = summarize(worse_records)
    current = persist_run(tmp_path / "current", worse_records, worse_rows, {"run_id": "new"})
    report = compare_summaries(read_summary_csv(previous.summary), read_summary_csv(current.summary))
    assert report.ok is False
    assert report.failures[0].metric == "quality_mean"
