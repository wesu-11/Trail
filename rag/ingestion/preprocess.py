"""Conservative text normalization.

Rules are deterministic and are applied once, when the document text is built.
The chunk text is a slice of the normalized document text, so quote verification
built on chunk text is automatically consistent with the indexing text.

The normalization is deliberately narrow: it fixes PDF artifacts (ligatures,
soft hyphens, line-break hyphenation, zero-width characters, whitespace) but does
not fold Unicode, lower-case, or strip mathematical symbols.  Aggressive cleaning
would change evidence and break quote matching.
"""

from __future__ import annotations

import re
import unicodedata

from rag.ingestion.types import Line

_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
}

_ZERO_WIDTH = {
    "\u200b",  # zero width space
    "\u200c",  # zero width non-joiner
    "\u200d",  # zero width joiner
    "\u2060",  # word joiner
    "\ufeff",  # byte order mark
}

_HYPHENS = {"\u2010", "\u2011"}  # keep en dash and minus sign intact

_WHITESPACE_RE = re.compile(r"[ \t\u00a0\u2000-\u200a\u202f\u205f]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

# A word broken across lines: "informa-" + "tion".  Only join when the next line
# starts with a lower-case letter; "state-of-" + "the-art" keeps its hyphens.
_LINE_BREAK_HYPHEN_RE = re.compile(r"(?<=[A-Za-z])-\n(?=[a-z][a-z'\u2019]*(?=\s|$))")


def normalize_line(text: str) -> str:
    """Normalize a single extracted line without changing its meaning."""

    for ligature, replacement in _LIGATURES.items():
        text = text.replace(ligature, replacement)
    for character in _ZERO_WIDTH:
        text = text.replace(character, "")
    text = text.replace("\u00ad", "")  # soft hyphen
    text = text.replace("\u00a0", " ")
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def normalize_hyphens(text: str) -> str:
    """Map unicode hyphen variants to ASCII without touching minus signs in math."""

    for hyphen in _HYPHENS:
        text = text.replace(hyphen, "-")
    return text


def join_hyphenated_lines(text: str) -> str:
    """Undo end-of-line hyphenation in already joined text."""

    return _LINE_BREAK_HYPHEN_RE.sub("", text)


def normalize_document_text(text: str) -> str:
    text = normalize_hyphens(text)
    text = join_hyphenated_lines(text)
    return _MULTI_NEWLINE_RE.sub("\n\n", text).strip()


def normalize_lines(lines: list[Line]) -> list[Line]:
    normalized: list[Line] = []
    for line in lines:
        text = normalize_line(line.text)
        if not text:
            continue
        normalized.append(
            Line(
                text=text,
                page=line.page,
                x0=line.x0,
                x1=line.x1,
                top=line.top,
                bottom=line.bottom,
                size=line.size,
                bold=line.bold,
                column=line.column,
            )
        )
    return normalized


def detect_language_hint(text: str) -> str | None:
    """Return ``"non-english"`` when the text looks predominantly non-Latin.

    This is a cheap guard, not a language detector: English papers may contain
    Greek letters and math, so only a strong non-Latin letter share is flagged.
    """

    letters = [character for character in text if character.isalpha()]
    if not letters:
        return None
    latin = sum(
        1
        for character in letters
        if unicodedata.name(character, "").startswith("LATIN")
    )
    return None if latin / len(letters) >= 0.7 else "non-english"


__all__ = [
    "detect_language_hint",
    "join_hyphenated_lines",
    "normalize_document_text",
    "normalize_hyphens",
    "normalize_line",
    "normalize_lines",
]
