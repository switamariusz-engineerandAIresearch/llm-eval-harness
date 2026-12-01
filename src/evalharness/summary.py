"""Aggregate per-case records into one row per prompt variant."""

from __future__ import annotations

import math

from evalharness.pricing import estimate_cost_usd

SUMMARY_FIELDS = (
    "run_id",
    "created_at",
    "backend",
    "model",
    "variant",
    "n_cases",
    "quality_mean",
    "exact_match_rate",
    "rubric_pass_rate",
    "latency_mean_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "prompt_tokens_sum",
    "completion_tokens_sum",
    "total_tokens_sum",
    "prompt_tokens_mean",
    "completion_tokens_mean",
    "cost_estimated_usd",
    "cost_is_estimated",
)


def mean(values: list[float]) -> float:
    if not values:
        raise ValueError("mean of an empty series")
    return sum(values) / len(values)


def percentile(values: list[float], percent: float) -> float:
    """Linear percentile. `percent` is in [0, 100].

    The rank is `(n - 1) * percent / 100` on the sorted values, with linear
    interpolation between neighbors.
    """
    if not values:
        raise ValueError("percentile of an empty series")
    if percent < 0 or percent > 100:
        raise ValueError("percent must be between 0 and 100")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (percent / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def summarize(records: list[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    order: list[str] = []
    for record in records:
        variant = record["variant"]
        if variant not in groups:
            groups[variant] = []
            order.append(variant)
        groups[variant].append(record)

    rows = []
    for variant in order:
        rows.append(_summarize_variant(groups[variant]))
    return rows


def _summarize_variant(records: list[dict]) -> dict:
    first = records[0]
    latencies = [float(record["latency_ms"]) for record in records]
    prompt_tokens = [int(record["prompt_tokens"]) for record in records]
    completion_tokens = [int(record["completion_tokens"]) for record in records]
    prompt_sum = sum(prompt_tokens)
    completion_sum = sum(completion_tokens)
    n_cases = len(records)
    return {
        "run_id": first["run_id"],
        "created_at": first["created_at"],
        "backend": first["backend"],
        "model": first["model"],
        "variant": first["variant"],
        "n_cases": n_cases,
        "quality_mean": mean([float(record["quality_score"]) for record in records]),
        "exact_match_rate": mean([1.0 if record["exact_match"] else 0.0 for record in records]),
        "rubric_pass_rate": mean([1.0 if record["rubric_pass"] else 0.0 for record in records]),
        "latency_mean_ms": mean(latencies),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "prompt_tokens_sum": prompt_sum,
        "completion_tokens_sum": completion_sum,
        "total_tokens_sum": prompt_sum + completion_sum,
        "prompt_tokens_mean": prompt_sum / n_cases,
        "completion_tokens_mean": completion_sum / n_cases,
        "cost_estimated_usd": estimate_cost_usd(prompt_sum, completion_sum),
        "cost_is_estimated": True,
    }
