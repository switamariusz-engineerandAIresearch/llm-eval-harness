"""Write a run to JSONL, a summary CSV, and an append-only history CSV."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from evalharness.summary import SUMMARY_FIELDS

RECORD_FIELDS = (
    "run_id",
    "created_at",
    "backend",
    "model",
    "variant",
    "case_id",
    "question",
    "expected",
    "prompt",
    "output",
    "quality_score",
    "exact_match",
    "rubric_pass",
    "latency_ms",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "cost_estimated_usd",
    "cost_is_estimated",
    "price_table_id",
    "tokenizer",
)

_FLOAT_DIGITS = {
    "quality_mean": 10,
    "exact_match_rate": 10,
    "rubric_pass_rate": 10,
    "latency_mean_ms": 6,
    "latency_p50_ms": 6,
    "latency_p95_ms": 6,
    "prompt_tokens_mean": 6,
    "completion_tokens_mean": 6,
    "cost_estimated_usd": 12,
}


@dataclass(frozen=True)
class RunPaths:
    jsonl: Path
    summary: Path
    history: Path
    manifest: Path


def persist_run(
    output_dir: Path,
    records: list[dict],
    summary_rows: list[dict],
    manifest: dict,
) -> RunPaths:
    if not records:
        raise ValueError("refusing to persist an empty run")
    run_id = records[0]["run_id"]
    runs_dir = output_dir / "runs"
    summaries_dir = output_dir / "summaries"
    runs_dir.mkdir(parents=True, exist_ok=True)
    summaries_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = runs_dir / f"{run_id}.jsonl"
    summary_path = summaries_dir / f"{run_id}.csv"
    history_path = output_dir / "history.csv"
    manifest_path = runs_dir / f"{run_id}.manifest.json"

    _write_jsonl(jsonl_path, records)
    _write_summary(summary_path, summary_rows)
    _append_history(history_path, summary_rows)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return RunPaths(jsonl=jsonl_path, summary=summary_path, history=history_path, manifest=manifest_path)


def read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(json.loads(stripped))
    return records


def read_summary_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no header")
        missing = [field for field in SUMMARY_FIELDS if field not in reader.fieldnames]
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(missing)}")
        return list(reader)


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            missing = [field for field in RECORD_FIELDS if field not in record]
            if missing:
                raise ValueError(f"record missing fields: {', '.join(missing)}")
            handle.write(json.dumps({field: record[field] for field in RECORD_FIELDS}, ensure_ascii=False))
            handle.write("\n")


def _format_summary_row(row: dict) -> dict[str, str]:
    formatted: dict[str, str] = {}
    for field in SUMMARY_FIELDS:
        value = row[field]
        if field in _FLOAT_DIGITS:
            formatted[field] = f"{float(value):.{_FLOAT_DIGITS[field]}f}"
        elif field == "cost_is_estimated":
            formatted[field] = "true" if value else "false"
        else:
            formatted[field] = str(value)
    return formatted


def _write_summary(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SUMMARY_FIELDS))
        writer.writeheader()
        for row in rows:
            writer.writerow(_format_summary_row(row))


def _append_history(path: Path, rows: list[dict]) -> None:
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SUMMARY_FIELDS))
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow(_format_summary_row(row))
