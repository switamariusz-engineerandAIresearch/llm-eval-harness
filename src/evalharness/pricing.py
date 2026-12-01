"""Documented rate card for estimated cost.

Local runs are free. The harness still prices every call so a local run and a
hosted run share one cost axis. Every stored cost is an estimate, never an
invoice. The flag cost_is_estimated is always true.

Rate card `reference-mini-chat-2025-11` (fixed November 2025 monitoring rates):

- input:  0.15 USD per 1,000,000 tokens
- output: 0.60 USD per 1,000,000 tokens
"""

from __future__ import annotations

PRICE_TABLE_ID = "reference-mini-chat-2025-11"
INPUT_USD_PER_MILLION_TOKENS = 0.15
OUTPUT_USD_PER_MILLION_TOKENS = 0.60

PRICE_TABLE = {
    "id": PRICE_TABLE_ID,
    "input_usd_per_million_tokens": INPUT_USD_PER_MILLION_TOKENS,
    "output_usd_per_million_tokens": OUTPUT_USD_PER_MILLION_TOKENS,
    "currency": "USD",
    "estimated": True,
    "notes": (
        "Fixed monitoring rate card. Local inference is not billed. "
        "cost_estimated_usd applies these rates to measured token counts."
    ),
}


def estimate_cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    if prompt_tokens < 0 or completion_tokens < 0:
        raise ValueError("token counts must be non-negative")
    return (
        prompt_tokens * INPUT_USD_PER_MILLION_TOKENS
        + completion_tokens * OUTPUT_USD_PER_MILLION_TOKENS
    ) / 1_000_000
