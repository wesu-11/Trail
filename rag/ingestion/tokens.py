"""Tokenizer approximation used for chunk sizing.

The project deliberately avoids a heavy tokenizer dependency in ingestion.  The
approximation counts word-like runs as roughly four characters per token (so a
long word is not counted as a single token) plus one token per punctuation mark.
It errs on the conservative side: an underestimate of the real token count would
let a chunk exceed the embedding model's 256-token limit, while an overestimate
only makes chunks slightly smaller.  The counter is injectable so a real
tokenizer can be supplied later without touching the chunker.
"""

from __future__ import annotations

import re
from collections.abc import Callable

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    total = 0
    for match in _TOKEN_RE.finditer(text):
        token = match.group()
        if _WORD_RE.fullmatch(token):
            total += max(1, (len(token) + _CHARS_PER_TOKEN - 1) // _CHARS_PER_TOKEN)
        else:
            total += 1
    return total


TokenCounter = Callable[[str], int]

__all__ = ["TokenCounter", "estimate_tokens"]
