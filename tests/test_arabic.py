"""Arabic normalization, lexical analysis, RTL display and PDF-extraction repair.

The mojibake fixtures below were produced by shaping real Arabic sentences with
`arabic-reshaper` + `python-bidi` and are frozen here as literals, so the test suite
never depends on those packages.
"""

from __future__ import annotations

import pytest

from mishkat.arabic import (
    ARABIC_DIACRITICS,
    ARABIC_STOPWORDS,
    PRESENTATION_FORMS,
    analyze,
    arabic_ratio,
    bidi_label,
    clean_display_text,
    collapse_whitespace,
    contains_arabic,
    contains_normalized,
    deshape,
    detect_language_tokens,
    fold_digits,
    has_presentation_forms,
    is_arabic_char,
    is_rtl,
    isolate,
    keyword_set,
    looks_visual_order,
    normalize_for_index,
    remove_invisible,
    repair_pdf_extraction,
    strip_bidi_marks,
    strip_diacritics,
    strip_tatweel,
    token_overlap,
    tokenize,
    truncate_display,
)

# --- mojibake fixtures: shaped Arabic in visual order, as a bad PDF stores it -------
MOJIBAKE_SIMPLE = ".ﺔﻴﺒﺼﻌﻟﺍ ﺕﺎﻜﺒﺸﻟﺍ ﻲﻓ ﻲﺗﺍﺬﻟﺍ ﻩﺎﺒﺘﻧﻻﺍ"
CLEAN_SIMPLE = "الانتباه الذاتي في الشبكات العصبية."

MOJIBAKE_PARENS = ".(2017) ﺱﻭﺅﺮﻟﺍ ﺩﺪﻌﺘﻤﻟﺍ ﻩﺎﺒﺘﻧﻻﺍ ﺔﻴﻟﺁ ﻰﻠﻋ ﺪﻤﺘﻌﺗ ﺕﻻﻮﺤﻤﻟﺍ"
CLEAN_PARENS = "المحولات تعتمد على آلية الانتباه المتعدد الرؤوس (2017)."

MOJIBAKE_MSE = ".ﺄﻄﺨﻟﺍ ﻊﺑﺮﻣ ﻂﺳﻮﺘﻣ ﻞﻠﻘﻳ ﻲﻄﺨﻟﺍ ﺭﺍﺪﺤﻧﻻﺍ"
CLEAN_MSE = "الانحدار الخطي يقلل متوسط مربع الخطأ."

SHAPED_LOGICAL = "ﺍﻟﺸﺒﻜﺎﺕ ﺍﻟﻌﺼﺒﻴﺔ"  # shaped but stored in logical order


# --------------------------------------------------------------------- detection


def test_is_arabic_char() -> None:
    assert is_arabic_char("ا")
    assert is_arabic_char("ة")
    assert not is_arabic_char("a")
    assert not is_arabic_char("1")


@pytest.mark.parametrize(
    ("text", "expected"),
    [("الانتباه", 1.0), ("attention", 0.0), ("", 0.0), ("123 !!", 0.0)],
)
def test_arabic_ratio(text: str, expected: float) -> None:
    assert arabic_ratio(text) == expected


def test_arabic_ratio_ignores_digits_and_punctuation() -> None:
    assert arabic_ratio("الانتباه 2017 !!") == 1.0


def test_mixed_ratio_is_between() -> None:
    ratio = arabic_ratio("الانتباه self-attention")
    assert 0.0 < ratio < 1.0


def test_contains_arabic_and_is_rtl() -> None:
    assert contains_arabic("hello الانتباه")
    assert not contains_arabic("hello")
    assert is_rtl("الشبكات العصبية العميقة")
    assert not is_rtl("deep neural networks")


# --------------------------------------------------------------------- cleaning


def test_strip_diacritics_removes_every_haraka() -> None:
    assert strip_diacritics("الطَّالِبُ يَقْرَأُ") == "الطالب يقرأ"
    assert all(char not in strip_diacritics("مُحَمَّدٌ") for char in ARABIC_DIACRITICS)


def test_strip_tatweel() -> None:
    assert strip_tatweel("مســـألة") == "مسألة"


def test_remove_invisible_strips_bidi_and_zero_width() -> None:
    dirty = "الشبكات‏​ العصبية‫"
    assert remove_invisible(dirty) == "الشبكات العصبية"


def test_collapse_whitespace() -> None:
    assert collapse_whitespace("  a   b \n\n\n\n c  ") == "a b\n\nc"


def test_clean_display_text_preserves_diacritics() -> None:
    original = "الطَّالِبُ‏  يَقْرَأُ"
    cleaned = clean_display_text(original)
    assert "َّ" in cleaned or "ّ" in cleaned
    assert "‏" not in cleaned
    assert cleaned == "الطَّالِبُ يَقْرَأُ"


def test_fold_digits_handles_both_arabic_indic_families() -> None:
    assert fold_digits("الصفحة ٢٣") == "الصفحة 23"
    assert fold_digits("۴۵۶") == "456"


# ----------------------------------------------------------------- normalization


def test_normalize_folds_diacritics_and_hamza() -> None:
    assert normalize_for_index("الطَّالِبُ يَقْرَأُ") == "الطالب يقرا"


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("مسـألة", "مسالة"),
        ("إسلام", "اسلام"),
        ("أحمد", "احمد"),
        ("مدرسة", "مدرسه"),
        ("علي", "على"),
        ("مسؤول", "مسوول"),
        ("شيء", "شيء"),
    ],
)
def test_normalization_makes_orthographic_variants_equal(left: str, right: str) -> None:
    assert normalize_for_index(left) == normalize_for_index(right)


def test_normalize_lowercases_latin_and_folds_punctuation() -> None:
    assert normalize_for_index("Self-Attention؟") == "self-attention?"
    assert normalize_for_index("أ، ب") == "ا, ب"


def test_normalize_is_idempotent() -> None:
    once = normalize_for_index("الطَّالِبُ يَقْرَأُ الكِتابَ")
    assert normalize_for_index(once) == once


def test_normalize_never_produces_mojibake() -> None:
    """Every character surviving normalization is Arabic, ASCII or whitespace."""
    text = "الشبكات العصبية العميقة (Deep Neural Networks) — ٢٠١٧"
    result = normalize_for_index(text)
    assert "�" not in result
    for char in result:
        assert is_arabic_char(char) or char.isascii() or char.isspace(), repr(char)


def test_empty_input_is_handled_everywhere() -> None:
    assert normalize_for_index("") == ""
    assert analyze("") == []
    assert tokenize("") == []
    assert keyword_set("") == []


# ---------------------------------------------------------------------- lexical


def test_tokenize_keeps_arabic_and_latin_words() -> None:
    assert tokenize("الانتباه self attention 2017") == [
        "الانتباه",
        "self",
        "attention",
        "2017",
    ]


def test_analyze_drops_arabic_stopwords() -> None:
    tokens = analyze("ما هو الانتباه الذاتي في المحولات؟")
    assert tokens == ["الانتباه", "الذاتي", "المحولات"]
    assert not set(tokens) & {normalize_for_index(word) for word in ARABIC_STOPWORDS}


def test_analyze_drops_english_stopwords() -> None:
    assert analyze("What is the self-attention in a Transformer?") == [
        "self",
        "attention",
        "transformer",
    ]


def test_analyze_can_keep_stopwords() -> None:
    tokens = analyze("ما هو الانتباه", remove_stopwords=False)
    assert "ما" in tokens


def test_analyze_is_language_agnostic_on_mixed_text() -> None:
    assert analyze("الانتباه الذاتي self-attention") == [
        "الانتباه",
        "الذاتي",
        "self",
        "attention",
    ]


def test_keyword_set_preserves_order_and_respects_limit() -> None:
    assert keyword_set("alpha beta alpha gamma") == ["alpha", "beta", "gamma"]
    assert len(keyword_set("one two three four five", limit=2)) == 2


def test_token_overlap() -> None:
    assert token_overlap("الشبكات العصبية", "الشبكات العصبية") == 1.0
    assert token_overlap("الشبكات العصبية", "المحولات والانتباه") == 0.0
    assert token_overlap("", "anything") == 0.0
    assert 0 < token_overlap("neural networks learn", "neural models learn") < 1


def test_contains_normalized_ignores_diacritics() -> None:
    assert contains_normalized("درس الطَّالِبُ الكتاب", "الطالب")
    assert not contains_normalized("درس الطالب", "المعلم")
    assert not contains_normalized("anything", "  ")


def test_detect_language_tokens() -> None:
    assert detect_language_tokens(["الشبكات", "العصبية"]) == 1.0
    assert detect_language_tokens(["neural", "networks"]) == 0.0
    assert detect_language_tokens([]) == 0.0
    assert detect_language_tokens(["  "]) == 0.0


# ---------------------------------------------------------------------- display


def test_isolate_wraps_in_directional_isolates() -> None:
    wrapped = isolate("lecture3.pdf")
    assert wrapped.startswith("⁨") and wrapped.endswith("⁩")
    assert isolate("") == ""


def test_bidi_label_keeps_mixed_scripts_readable() -> None:
    label = bidi_label("الشبكات العصبية", "ص 4")
    assert "‏" in label
    assert strip_bidi_marks(label).replace("⁨", "").replace("⁩", "") == label.replace("‏", "").replace(
        "⁨", ""
    ).replace("⁩", "")
    assert bidi_label() == ""


def test_bidi_label_direction_can_be_forced() -> None:
    assert bidi_label("Attention", "p. 4", rtl=True).startswith("‏")
    assert bidi_label("الشبكات", "ص 4", rtl=False).startswith("‎")


def test_truncate_display_cuts_on_word_boundary() -> None:
    text = "the quick brown fox jumps over the lazy dog"
    out = truncate_display(text, max_chars=20)
    assert out.endswith("…")
    assert len(out) <= 21
    assert truncate_display("short", max_chars=20) == "short"


def test_truncate_display_handles_a_single_long_token() -> None:
    out = truncate_display("a" * 100, max_chars=10)
    assert out == "a" * 10 + "…"


# ------------------------------------------------------- PDF extraction repair


def test_presentation_form_table_is_complete() -> None:
    assert PRESENTATION_FORMS["ﻻ"] == "لا"  # lam-alef isolated
    assert PRESENTATION_FORMS["ﺎ"] == "ا"  # alef final
    assert len(PRESENTATION_FORMS) > 700


def test_has_presentation_forms() -> None:
    assert has_presentation_forms(MOJIBAKE_SIMPLE)
    assert not has_presentation_forms(CLEAN_SIMPLE)
    assert not has_presentation_forms("plain english")


def test_deshape_maps_glyphs_back_to_letters() -> None:
    assert not has_presentation_forms(deshape(MOJIBAKE_SIMPLE))
    assert deshape(SHAPED_LOGICAL) == "الشبكات العصبية"
    assert deshape("nothing to do") == "nothing to do"


def test_looks_visual_order_distinguishes_storage_order() -> None:
    assert looks_visual_order(MOJIBAKE_SIMPLE)
    assert not looks_visual_order(SHAPED_LOGICAL)


@pytest.mark.parametrize(
    ("mojibake", "expected"),
    [
        (MOJIBAKE_SIMPLE, CLEAN_SIMPLE),
        (MOJIBAKE_PARENS, CLEAN_PARENS),
        (MOJIBAKE_MSE, CLEAN_MSE),
    ],
)
def test_repair_pdf_extraction_recovers_logical_text(mojibake: str, expected: str) -> None:
    assert repair_pdf_extraction(mojibake) == expected


def test_repair_handles_logical_order_shaped_text() -> None:
    assert repair_pdf_extraction(SHAPED_LOGICAL) == "الشبكات العصبية"


def test_repair_leaves_clean_text_untouched() -> None:
    assert repair_pdf_extraction(CLEAN_SIMPLE) == CLEAN_SIMPLE
    assert repair_pdf_extraction("Self-attention is O(n^2).") == "Self-attention is O(n^2)."


def test_repair_is_multiline_aware() -> None:
    mixed = f"Introduction\n{MOJIBAKE_SIMPLE}\nConclusion"
    repaired = repair_pdf_extraction(mixed)
    assert repaired.splitlines() == ["Introduction", CLEAN_SIMPLE, "Conclusion"]


def test_repaired_text_normalizes_identically_to_the_original() -> None:
    """The point of the repair: recovered text must retrieve like the real thing."""
    assert normalize_for_index(repair_pdf_extraction(MOJIBAKE_SIMPLE)) == normalize_for_index(
        CLEAN_SIMPLE
    )


def test_clean_display_text_expands_latin_ligatures() -> None:
    """PDF text layers emit ﬁ/ﬂ as single codepoints; search must not be broken by them."""
    assert clean_display_text("deﬁnition of a ﬂat ﬀ") == "definition of a flat ff"
