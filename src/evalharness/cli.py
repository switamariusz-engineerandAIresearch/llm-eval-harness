"""Command line interface for a local run and a regression check."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from evalharness import __version__
from evalharness.backends import (
    DEFAULT_MODEL_ID,
    LocalPolicyBackend,
    TransformersBackend,
    api_backend_from_env,
)
from evalharness.hardware import capture_hardware, capture_libraries
from evalharness.persistence import persist_run, read_summary_csv
from evalharness.pricing import PRICE_TABLE
from evalharness.prompts import VARIANTS
from evalharness.regression import Thresholds, compare_summaries
from evalharness.runner import run_evaluation
from evalharness.summary import summarize
from evalharness.tasks import CASES


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return command_run(args)
    if args.command == "regress":
        return command_regress(args)
    parser.error(f"unknown command {args.command}")
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evalharness")
    parser.add_argument("--version", action="version", version=f"evalharness {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="evaluate every prompt variant on the fixed task set")
    run_parser.add_argument(
        "--backend",
        choices=("auto", "transformers", "policy", "api"),
        default="auto",
        help="auto tries the local transformers model, then the deterministic policy",
    )
    run_parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    run_parser.add_argument("--max-new-tokens", type=int, default=64)
    run_parser.add_argument("--output-dir", default="results")

    regress_parser = subparsers.add_parser("regress", help="fail when a new summary regresses against a previous one")
    regress_parser.add_argument("--previous", required=True, type=Path)
    regress_parser.add_argument("--current", required=True, type=Path)
    regress_parser.add_argument("--max-quality-drop", type=float, default=0.05)
    regress_parser.add_argument("--max-latency-increase", type=float, default=0.25)
    regress_parser.add_argument("--max-cost-increase", type=float, default=0.25)
    return parser


def command_run(args: argparse.Namespace) -> int:
    backend = build_backend(args.backend, args.model, args.max_new_tokens)
    records = run_evaluation(backend, CASES, VARIANTS)
    rows = summarize(records)
    manifest = {
        "run_id": records[0]["run_id"],
        "backend": backend.name,
        "model": backend.model_id,
        "case_count": len(CASES),
        "variants": [name for name, _template in VARIANTS],
        "decoding": {
            "do_sample": False,
            "max_new_tokens": None if backend.name == "policy" else args.max_new_tokens,
        },
        "tokenizer": backend.tokenizer_name,
        "price_table": PRICE_TABLE,
        "hardware": capture_hardware(),
        "libraries": capture_libraries(),
    }
    paths = persist_run(Path(args.output_dir), records, rows, manifest)
    print(format_summary(rows))
    print(f"jsonl: {paths.jsonl}")
    print(f"summary: {paths.summary}")
    print(f"history: {paths.history}")
    print(f"manifest: {paths.manifest}")
    return 0


def command_regress(args: argparse.Namespace) -> int:
    report = compare_summaries(
        read_summary_csv(args.previous),
        read_summary_csv(args.current),
        Thresholds(
            max_quality_drop=args.max_quality_drop,
            max_latency_increase_ratio=args.max_latency_increase,
            max_cost_increase_ratio=args.max_cost_increase,
        ),
    )
    if report.ok:
        print("regression check passed")
        return 0
    for failure in report.failures:
        print(failure.detail, file=sys.stderr)
    return 1


def build_backend(kind: str, model_id: str, max_new_tokens: int):
    if kind == "policy":
        return LocalPolicyBackend()
    if kind == "api":
        return api_backend_from_env(max_new_tokens)
    if kind == "transformers":
        return TransformersBackend(model_id, max_new_tokens)
    try:
        return TransformersBackend(model_id, max_new_tokens)
    except Exception as exc:
        print(f"local model unavailable ({exc}); using the deterministic policy", file=sys.stderr)
        return LocalPolicyBackend()


def format_summary(rows: list[dict]) -> str:
    header = (
        "variant",
        "n",
        "quality_mean",
        "exact_match_rate",
        "rubric_pass_rate",
        "latency_mean_ms",
        "latency_p50_ms",
        "latency_p95_ms",
        "total_tokens_sum",
        "cost_estimated_usd",
    )
    lines = ["\t".join(header)]
    for row in rows:
        lines.append(
            "\t".join(
                [
                    str(row["variant"]),
                    str(row["n_cases"]),
                    f"{row['quality_mean']:.10f}",
                    f"{row['exact_match_rate']:.10f}",
                    f"{row['rubric_pass_rate']:.10f}",
                    f"{row['latency_mean_ms']:.6f}",
                    f"{row['latency_p50_ms']:.6f}",
                    f"{row['latency_p95_ms']:.6f}",
                    str(row["total_tokens_sum"]),
                    f"{row['cost_estimated_usd']:.12f}",
                ]
            )
        )
    return "\n".join(lines)
