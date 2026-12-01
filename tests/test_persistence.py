import csv
from datetime import datetime, timezone

from evalharness.persistence import RECORD_FIELDS, persist_run, read_jsonl, read_summary_csv
from evalharness.prompts import VARIANTS
from evalharness.runner import run_evaluation
from evalharness.summary import summarize
from evalharness.tasks import Case


class _FixedBackend:
    name = "policy"
    model_id = "local-deterministic-policy"
    tokenizer_name = "regex"

    def generate(self, prompt: str):
        from evalharness.backends import Generation

        if "Final answer:" in prompt:
            text = "Reasoning: worked it out. The result is 19.\nFinal answer: 19"
            completion_tokens = 12
        else:
            text = "19"
            completion_tokens = 1
        return Generation(
            text=text,
            latency_ms=3.5,
            prompt_tokens=8,
            completion_tokens=completion_tokens,
        )


def test_run_persists_jsonl_summary_and_history(tmp_path):
    cases = (Case("arith-01", "What is 12 + 7?", "19"),)
    records = run_evaluation(
        _FixedBackend(),
        cases,
        VARIANTS,
        created_at=datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc),
        run_id="20261130T120000Z-policy",
    )
    assert len(records) == 2
    by_variant = {record["variant"]: record for record in records}
    assert by_variant["baseline"]["quality_score"] == 1.0
    assert by_variant["baseline"]["exact_match"] is True
    assert by_variant["improved"]["quality_score"] == 0.5
    assert by_variant["improved"]["exact_match"] is False
    assert by_variant["improved"]["rubric_pass"] is True
    assert by_variant["baseline"]["cost_is_estimated"] is True
    assert by_variant["baseline"]["latency_ms"] == 3.5
    assert by_variant["baseline"]["total_tokens"] == 9
    for record in records:
        for field in RECORD_FIELDS:
            assert field in record

    rows = summarize(records)
    manifest = {"run_id": "20261130T120000Z-policy", "case_count": 1}
    paths = persist_run(tmp_path, records, rows, manifest)

    loaded = read_jsonl(paths.jsonl)
    assert [row["variant"] for row in loaded] == ["baseline", "improved"]
    assert loaded[0]["output"] == "19"
    assert "Final answer: 19" in loaded[1]["output"]

    summary_rows = read_summary_csv(paths.summary)
    assert summary_rows[0]["quality_mean"] == "1.0000000000"
    assert summary_rows[1]["quality_mean"] == "0.5000000000"
    assert summary_rows[0]["cost_is_estimated"] == "true"
    assert summary_rows[0]["latency_mean_ms"] == "3.500000"
    assert summary_rows[0]["n_cases"] == "1"

    history_rows = list(csv.DictReader(paths.history.open(encoding="utf-8")))
    assert len(history_rows) == 2

    second = persist_run(
        tmp_path,
        [{**record, "run_id": "20261130T130000Z-policy"} for record in records],
        [{**row, "run_id": "20261130T130000Z-policy"} for row in rows],
        {"run_id": "20261130T130000Z-policy"},
    )
    history_rows = list(csv.DictReader(second.history.open(encoding="utf-8")))
    assert [row["run_id"] for row in history_rows].count("20261130T120000Z-policy") == 2
    assert [row["run_id"] for row in history_rows].count("20261130T130000Z-policy") == 2
    header_lines = second.history.read_text(encoding="utf-8").splitlines()
    assert header_lines[0].startswith("run_id,")
    assert sum(line.startswith("run_id,") for line in header_lines) == 1
