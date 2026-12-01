"""Run every prompt variant on every case and attach scores and cost."""

from __future__ import annotations

from datetime import datetime, timezone

from evalharness.pricing import PRICE_TABLE_ID, estimate_cost_usd
from evalharness.prompts import render
from evalharness.scoring import score_output
from evalharness.tasks import Case


def run_evaluation(
    backend,
    cases: tuple[Case, ...] | list[Case],
    variants: tuple[tuple[str, str], ...] | list[tuple[str, str]],
    *,
    created_at: datetime | None = None,
    run_id: str | None = None,
) -> list[dict]:
    moment = created_at or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    stamp = moment.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    resolved_run_id = run_id or f"{stamp}-{backend.name}"
    created = moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    records: list[dict] = []
    for variant_name, template in variants:
        for case in cases:
            prompt = render(template, case.question)
            generation = backend.generate(prompt)
            score = score_output(generation.text, case.expected)
            prompt_tokens = int(generation.prompt_tokens)
            completion_tokens = int(generation.completion_tokens)
            records.append(
                {
                    "run_id": resolved_run_id,
                    "created_at": created,
                    "backend": backend.name,
                    "model": backend.model_id,
                    "variant": variant_name,
                    "case_id": case.case_id,
                    "question": case.question,
                    "expected": case.expected,
                    "prompt": prompt,
                    "output": generation.text,
                    "quality_score": score.quality_score,
                    "exact_match": score.exact_match,
                    "rubric_pass": score.rubric_pass,
                    "latency_ms": generation.latency_ms,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                    "cost_estimated_usd": estimate_cost_usd(prompt_tokens, completion_tokens),
                    "cost_is_estimated": True,
                    "price_table_id": PRICE_TABLE_ID,
                    "tokenizer": backend.tokenizer_name,
                }
            )
    return records
