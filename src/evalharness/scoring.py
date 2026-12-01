"""Score a model output against a short gold string.

Normalization casefolds text and collapses whitespace. Punctuation is kept,
so a trailing period does not match.

quality_score
    1.0 when the full output matches the gold string
    0.5 when it does not, but the lenient rubric recovers the gold answer
    0.0 otherwise

exact_match is the production contract (full output).
rubric_pass is the lenient check: a JSON "answer" field, otherwise the last
"Final answer:" line, otherwise the full output.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

_FINAL_ANSWER = re.compile(r"final answer\s*:\s*(.*)", re.IGNORECASE)


@dataclass(frozen=True)
class Score:
    quality_score: float
    exact_match: bool
    rubric_pass: bool


def normalize(text: str) -> str:
    return " ".join(text.strip().split()).casefold()


def _strip_fence(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _json_answer(text: str) -> str | None:
    raw = _strip_fence(text)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or "answer" not in data:
        return None
    value = data["answer"]
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return str(value)
    if isinstance(value, str):
        return value
    return None


def rubric_candidate(text: str) -> str:
    parsed = _json_answer(text)
    if parsed is not None:
        return parsed
    matches = _FINAL_ANSWER.findall(text)
    if matches:
        return matches[-1]
    return text


def score_output(output: str, expected: str) -> Score:
    exact_match = normalize(output) == normalize(expected)
    rubric_pass = normalize(rubric_candidate(output)) == normalize(expected)
    if exact_match:
        quality = 1.0
    elif rubric_pass:
        quality = 0.5
    else:
        quality = 0.0
    return Score(quality_score=quality, exact_match=exact_match, rubric_pass=rubric_pass)
