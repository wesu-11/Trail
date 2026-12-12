"""Embedding input construction.

The stored chunk text is always the exact document slice.  The *embedding input*
may include context (paper title and section path).  Both the chunker (to reserve
context tokens) and the pipeline (to build the final input) use these helpers so
the budget and the actual input can never disagree.
"""

from __future__ import annotations

PLAIN_TEXT = "plain-text"
SECTION_CONTEXT = "section-context"


def embedding_context_prefix(
    policy: str,
    title: str | None,
    section_path: str | None,
) -> str:
    if policy != SECTION_CONTEXT:
        return ""
    parts = [part.strip() for part in (title, section_path) if part and part.strip()]
    if not parts:
        return ""
    return "\n".join(parts) + "\n"


def build_embedding_input(
    text: str,
    *,
    policy: str,
    title: str | None = None,
    section_path: str | None = None,
) -> str:
    return embedding_context_prefix(policy, title, section_path) + text


__all__ = [
    "PLAIN_TEXT",
    "SECTION_CONTEXT",
    "build_embedding_input",
    "embedding_context_prefix",
]
