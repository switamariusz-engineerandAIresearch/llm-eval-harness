"""Compare a new summary to a previous summary.

The check fails when, for any variant present in the previous run:

- mean quality drops by more than `max_quality_drop` (absolute), or
- mean latency rises by more than `max_latency_increase_ratio`, or
- estimated cost rises by more than `max_cost_increase_ratio`.

A ratio is `(current - previous) / previous`. A previous value of 0 fails the
ratio check when the current value is positive. A missing previous variant
also fails. An extra variant in the new run does not.

Differences within 1e-9 of a threshold are not past it. That keeps a drop or
rise that lands on the threshold from failing because of binary rounding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Thresholds:
    max_quality_drop: float = 0.05
    max_latency_increase_ratio: float = 0.25
    max_cost_increase_ratio: float = 0.25


@dataclass(frozen=True)
class Failure:
    variant: str
    metric: str
    previous: float
    current: float
    limit: float
    detail: str


@dataclass(frozen=True)
class RegressionReport:
    failures: tuple[Failure, ...]

    @property
    def ok(self) -> bool:
        return not self.failures


def compare_summaries(
    previous_rows: list[dict],
    current_rows: list[dict],
    thresholds: Thresholds | None = None,
) -> RegressionReport:
    limits = thresholds or Thresholds()
    previous = _index(previous_rows)
    current = _index(current_rows)
    failures: list[Failure] = []
    for variant in previous:
        if variant not in current:
            failures.append(
                Failure(
                    variant=variant,
                    metric="presence",
                    previous=1.0,
                    current=0.0,
                    limit=1.0,
                    detail=f"variant {variant} is missing from the new run",
                )
            )
            continue
        prev = previous[variant]
        cur = current[variant]
        failures.extend(_quality_drop(variant, prev, cur, limits))
        failures.extend(_ratio_rise(variant, prev, cur, "latency_mean_ms", limits.max_latency_increase_ratio, "latency"))
        failures.extend(_ratio_rise(variant, prev, cur, "cost_estimated_usd", limits.max_cost_increase_ratio, "cost"))
    return RegressionReport(failures=tuple(failures))


def _index(rows: list[dict]) -> dict[str, dict]:
    indexed: dict[str, dict] = {}
    for row in rows:
        variant = str(row["variant"])
        if variant in indexed:
            raise ValueError(f"duplicate variant in summary: {variant}")
        indexed[variant] = row
    return indexed


_EPSILON = 1e-9


def _quality_drop(variant: str, previous: dict, current: dict, limits: Thresholds) -> list[Failure]:
    before = float(previous["quality_mean"])
    after = float(current["quality_mean"])
    drop = before - after
    if drop > limits.max_quality_drop + _EPSILON:
        return [
            Failure(
                variant=variant,
                metric="quality_mean",
                previous=before,
                current=after,
                limit=limits.max_quality_drop,
                detail=(
                    f"variant {variant} quality fell by {drop:.6f}, "
                    f"past the limit of {limits.max_quality_drop:.6f}"
                ),
            )
        ]
    return []


def _ratio_rise(
    variant: str,
    previous: dict,
    current: dict,
    field: str,
    limit: float,
    label: str,
) -> list[Failure]:
    before = float(previous[field])
    after = float(current[field])
    ratio = _increase_ratio(before, after)
    if ratio > limit + _EPSILON:
        return [
            Failure(
                variant=variant,
                metric=field,
                previous=before,
                current=after,
                limit=limit,
                detail=(
                    f"variant {variant} {label} rose by {ratio:.6f} of the previous value, "
                    f"past the limit of {limit:.6f}"
                ),
            )
        ]
    return []


def _increase_ratio(previous: float, current: float) -> float:
    delta = current - previous
    if previous == 0:
        if delta > 0:
            return math.inf
        return 0.0
    return delta / previous
