"""Token estimation and sentence splitting.

The estimator has to be calibrated per script: Arabic costs roughly 2.6 characters per
BPE token against Latin's 4.1, so a single English rule of thumb under-counts Arabic
chunks badly enough to produce oversized passages.
"""

from __future__ import annotations

import pytest

from mishkat.tokenization import (
    ARABIC_CHARS_PER_TOKEN,
    LATIN_CHARS_PER_TOKEN,
    count_words,
    estimate_tokens,
    split_sentences,
    split_sentences_with_spans,
    truncate_to_tokens,
)

ENGLISH = "Self-attention lets every token attend to every other token in the sequence."
ARABIC = "الانتباه الذاتي يسمح لكل رمز بالانتباه إلى كل رمز آخر في التسلسل."


def test_empty_text_costs_nothing() -> None:
    assert estimate_tokens("") == 0
    assert count_words("") == 0
    assert split_sentences("") == []
    assert split_sentences_with_spans("") == []


def test_estimates_grow_with_length() -> None:
    assert estimate_tokens(ENGLISH) < estimate_tokens(ENGLISH * 3)


def test_arabic_costs_more_tokens_per_character_than_latin() -> None:
    """Same visual length, different token cost — the whole point of the calibration."""
    assert ARABIC_CHARS_PER_TOKEN < LATIN_CHARS_PER_TOKEN
    per_char_ar = estimate_tokens(ARABIC) / len(ARABIC)
    per_char_en = estimate_tokens(ENGLISH) / len(ENGLISH)
    assert per_char_ar > per_char_en


def test_estimates_are_in_a_sane_range() -> None:
    """Sanity bounds against a real multilingual BPE count, not exact equality."""
    assert 12 <= estimate_tokens(ENGLISH) <= 24
    assert 16 <= estimate_tokens(ARABIC) <= 32


def test_any_nonempty_text_costs_at_least_one_token() -> None:
    assert estimate_tokens("a") == 1
    assert estimate_tokens(" ") == 1


def test_count_words() -> None:
    assert count_words(ENGLISH) == 12
    assert count_words(ARABIC) == 12
    assert count_words("   spaced   out   ") == 2


def test_split_sentences_handles_both_scripts() -> None:
    assert split_sentences("One. Two? Three!") == ["One.", "Two?", "Three!"]
    assert split_sentences("ما هو الانتباه؟ هو آلية ترجيح۔") == [
        "ما هو الانتباه؟",
        "هو آلية ترجيح۔",
    ]


def test_split_sentences_falls_back_to_the_whole_string() -> None:
    assert split_sentences("A heading with no terminator") == ["A heading with no terminator"]


def test_split_sentences_splits_on_newlines() -> None:
    assert split_sentences("First line\nSecond line") == ["First line", "Second line"]


def test_spans_index_back_into_the_source() -> None:
    text = "First sentence. Second sentence? Third one!"
    for start, end in split_sentences_with_spans(text):
        assert text[start:end].strip()
    assert len(split_sentences_with_spans(text)) == 3


def test_spans_distinguish_identical_repeated_sentences() -> None:
    text = "Same. Same. Same."
    spans = split_sentences_with_spans(text)
    assert len(spans) == 3
    assert len(set(spans)) == 3


def test_spans_cover_text_without_a_terminator() -> None:
    assert split_sentences_with_spans("no terminator here") == [(0, 18)]


@pytest.mark.parametrize("text", [ENGLISH, ARABIC])
def test_truncate_to_tokens_respects_the_budget(text: str) -> None:
    truncated = truncate_to_tokens(text, 5)
    assert truncated
    assert len(truncated) < len(text)
    assert estimate_tokens(truncated) <= 8  # allow the word-boundary overshoot


def test_truncate_is_a_no_op_when_it_already_fits() -> None:
    assert truncate_to_tokens(ENGLISH, 500) == ENGLISH


def test_truncate_to_zero_tokens_is_empty() -> None:
    assert truncate_to_tokens(ENGLISH, 0) == ""
    assert truncate_to_tokens(ENGLISH, -3) == ""


def test_truncate_handles_a_single_unbroken_token() -> None:
    assert truncate_to_tokens("x" * 400, 5) != ""
