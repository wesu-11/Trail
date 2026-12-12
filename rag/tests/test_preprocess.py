from __future__ import annotations

from rag.ingestion.preprocess import (
    detect_language_hint,
    join_hyphenated_lines,
    normalize_line,
)
from rag.ingestion.tokens import estimate_tokens


def test_ligatures_are_expanded() -> None:
    assert (
        normalize_line("e\ufb03cient classi\ufb01cation") == "efficient classification"
    )


def test_soft_hyphens_and_zero_width_characters_are_removed() -> None:
    assert normalize_line("infor\u00adma\u200btion") == "information"


def test_whitespace_is_collapsed_but_math_is_kept() -> None:
    assert normalize_line("a  +\u00a0 b   = c") == "a + b = c"
    assert (
        normalize_line("\u03b1 \u2264 \u03b2 \u00b7 \u03b3")
        == "\u03b1 \u2264 \u03b2 \u00b7 \u03b3"
    )


def test_line_break_hyphenation_is_joined() -> None:
    assert join_hyphenated_lines("hyphen-\nation") == "hyphenation"


def test_intentional_hyphens_and_dashes_are_preserved() -> None:
    assert join_hyphenated_lines("state-of-\nthe-art") == "state-of-\nthe-art"
    assert join_hyphenated_lines("range 1 \u2013 5") == "range 1 \u2013 5"
    assert join_hyphenated_lines("x \u2212 y") == "x \u2212 y"


def test_language_hint_flags_non_latin_text() -> None:
    assert detect_language_hint("This is an English sentence about models.") is None
    assert (
        detect_language_hint("\u0391\u0392\u0393 \u03b1\u03b2\u03b3 \u03b4\u03b5\u03b6")
        == "non-english"
    )


def test_token_estimate_is_monotonic() -> None:
    assert estimate_tokens("hello world") == 4
    assert estimate_tokens("f(x) = x + 1") > estimate_tokens("f x")
    assert estimate_tokens("a" * 400) > estimate_tokens("short")
