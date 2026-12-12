"""Tokenizer approximation used for chunk sizing.

The project deliberately avoids a heavy tokenizer dependency in ingestion.  The
approximation counts word-like runs plus individual punctuation marks, which tracks
BPE tokenizers closely enough for a 512-token chunk limit.  The counter is
injectable so a real tokenizer can be supplied later without touching the chunker.
"""

from __future__ import annotations

import re
from collections.abc import Callable

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def estimate_tokens(text: str) -> int:
    return len(_TOKEN_RE.findall(text))


TokenCounter = Callable[[str], int]

__all__ = ["TokenCounter", "estimate_tokens"]
