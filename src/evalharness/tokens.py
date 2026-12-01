"""Regex tokenizer used when a backend has no model vocabulary."""

from __future__ import annotations

import re

# A token is a word run or one non-space symbol.
_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_TOKEN.findall(text))
