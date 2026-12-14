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

# A word broken across lines: "informa-" + "tion".  The continuation may carry
# trailing punctuation ("tion,") or internal capitals ("naNet" in "Reti-naNet");
# both are plain broken words whose hyphen must be dropped.  Hyphenated
# remainders ("state-of-" + "the-art"), capitalised remainders ("MLP-" +
# "Mixer", "PyramidTNT-" + "S") and known prefixes ("sub-" + "patches.") are
# compounds: the hyphen is kept but the line break is removed so the compound
# stays one contiguous token.  Anything else (digits, symbols) keeps the break.
_TRAILING_PUNCTUATION = ".,;:!?%)]"
_PLAIN_WORD_RE = re.compile(r"^[a-z][A-Za-z'\u2019]*[.,;:!?)\]]*$")
_PREFIX_KEEP_HYPHEN = frozenset(
    {
        "anti",
        "co",
        "cross",
        "hyper",
        "inter",
        "intra",
        "macro",
        "meta",
        "micro",
        "multi",
        "post",
        "pre",
        "pseudo",
        "quasi",
        "self",
        "semi",
        "sub",
        "super",
        "ultra",
    }
)


def hyphen_join_mode(previous: str, following: str) -> str:
    """How a line ending in ``-`` joins the next line: ``drop``, ``keep`` or ``break``.

    ``drop``  - broken word: remove the hyphen and the line break.
    ``keep``  - compound/proper name: keep the hyphen, remove the line break.
    ``break`` - unrelated lines (digits, math symbols): keep hyphen and break.
    """

    if not previous.endswith("-") or len(previous) < 2:
        return "break"
    if not previous[-2].isalpha() or not following:
        return "break"
    if not following[0].isalpha():
        return "break"
    if following[0].isupper():
        # Distinguish a broken word scrambled into capitals ("infor-" +
        # "MATION": lower-case fragment + all-caps continuation -> drop the
        # hyphen, like any broken word) from legitimate compounds whose
        # fragment is an acronym, a camel-case model name or a capitalised
        # proper noun ("MLP-" + "Mixer", "PyramidTNT-" + "S", "New-" +
        # "York" -> keep the hyphen).  The extraction-quality scorer in
        # rag.ingestion.pdf applies the same distinction.
        last = previous[:-1].split()[-1] if previous[:-1].split() else ""
        fragment = last.split("-")[-1]
        following_token = following.split()[0].rstrip(_TRAILING_PUNCTUATION)
        if (
            fragment.isalpha()
            and fragment.islower()
            and following_token.isalpha()
            and following_token.isupper()
            and len(following_token) > 1
        ):
            return "drop"
        return "keep"
    token = following.split()[0]
    core = token.rstrip(_TRAILING_PUNCTUATION)
    if "-" in core[1:]:
        # "tokens-" + "to-token", "state-of-" + "the-art": the following
        # fragment is itself hyphenated, so the break hyphen is a compound
        # hyphen.
        return "keep"
    if not _PLAIN_WORD_RE.match(token):
        return "break"
    last_word = previous[:-1].split()[-1] if previous[:-1].split() else ""
    fragment = last_word.split("-")[-1].casefold()
    if fragment in _PREFIX_KEEP_HYPHEN:
        return "keep"
    return "drop"


def should_join_hyphenated(previous: str, following: str) -> bool:
    """Whether ``following`` continues ``previous`` without a line break."""

    return hyphen_join_mode(previous, following) != "break"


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
    """Undo end-of-line hyphenation in already joined text.

    Uses the same ``hyphen_join_mode`` rule as block building so document text
    and metadata always agree: broken words lose their hyphen, compounds keep
    theirs but lose the line break.
    """

    lines = text.split("\n")
    result: list[str] = []
    for index, line in enumerate(lines):
        if index == 0:
            result.append(line)
            continue
        mode = hyphen_join_mode(lines[index - 1], line)
        if mode == "drop":
            result[-1] = result[-1][:-1] + line
        elif mode == "keep":
            result[-1] = result[-1] + line
        else:
            result.append(line)
    return "\n".join(result)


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
    "hyphen_join_mode",
    "join_hyphenated_lines",
    "normalize_document_text",
    "normalize_hyphens",
    "normalize_line",
    "normalize_lines",
    "should_join_hyphenated",
]
