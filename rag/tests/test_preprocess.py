from __future__ import annotations

from rag.ingestion.preprocess import (
    detect_language_hint,
    hyphen_join_mode,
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
    # Compounds keep their hyphen but lose the line break so the token (and
    # any quote spanning it) stays contiguous.
    assert join_hyphenated_lines("state-of-\nthe-art") == "state-of-the-art"
    assert join_hyphenated_lines("range 1 \u2013 5") == "range 1 \u2013 5"
    assert join_hyphenated_lines("x \u2212 y") == "x \u2212 y"


def test_broken_word_with_trailing_punctuation_is_joined() -> None:
    assert join_hyphenated_lines("informa-\ntion, is preserved") == (
        "information, is preserved"
    )
    assert join_hyphenated_lines("detec-\ntion, PyramidTNT-S works") == (
        "detection, PyramidTNT-S works"
    )
    assert join_hyphenated_lines("architec-\ntures.") == "architectures."


def test_camelcase_continuation_is_joined() -> None:
    assert join_hyphenated_lines("Reti-\nnaNet detectors") == "RetinaNet detectors"
    assert hyphen_join_mode("Reti-", "naNet detectors") == "drop"


def test_compounds_keep_hyphen_without_break() -> None:
    assert hyphen_join_mode("tokens-", "to-token transformation") == "keep"
    assert hyphen_join_mode("MLP-", "Mixer model") == "keep"
    assert hyphen_join_mode("PyramidTNT-", "S and more") == "keep"
    assert hyphen_join_mode("English-", "to-German translation") == "keep"
    assert hyphen_join_mode("sub-", "patches.") == "keep"
    assert join_hyphenated_lines("sub-\npatches.") == "sub-patches."


def test_uppercase_continuations_distinguish_broken_words_from_compounds() -> None:
    # Broken word scrambled into capitals: lower-case fragment + all-caps
    # continuation -> drop, exactly like a lower-case broken word.
    assert hyphen_join_mode("infor-", "MATION is scrambled") == "drop"
    assert join_hyphenated_lines("infor-\nMATION is scrambled") == (
        "inforMATION is scrambled"
    )
    # Legitimate compounds keep their hyphen.
    assert hyphen_join_mode("MLP-", "Mixer model") == "keep"
    assert hyphen_join_mode("PyramidTNT-", "S and more") == "keep"
    assert hyphen_join_mode("Hire-MLP-", "S [8] by 0.9") == "keep"
    assert hyphen_join_mode("New-", "York style") == "keep"
    assert hyphen_join_mode("Pyramid-", "TNT baselines") == "keep"


def test_non_word_continuations_keep_the_break() -> None:
    assert hyphen_join_mode("range-", "23 values") == "break"
    assert hyphen_join_mode("x -", "1 + y") == "break"
    assert hyphen_join_mode("word", "next line") == "break"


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
