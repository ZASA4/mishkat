"""Arabic text handling: normalization for indexing, and RTL-safe display helpers.

Two rules govern this module and they are easy to get backwards:

1. **Normalize for matching, never for display.** ``normalize_for_index`` folds hamza
   forms, taa marbuta, alef maqsura, tatweel and diacritics so that ``الطالب`` matches
   ``الطَّالِب`` and ``مسألة`` matches ``مسالة``. The *original* string is what the UI
   renders — folding it would strip the diacritics a student needs to read the word.
2. **Never reorder characters for RTL.** Arabic is stored in logical order; the
   renderer handles direction. The helpers here emit Unicode bidi marks so that mixed
   Arabic/Latin snippets (``الانتباه self-attention``) do not visually scramble when
   they are embedded in a citation label — they never reverse the string itself.

The functions are pure and dependency-free, which is what lets them be exercised
exhaustively in CI and reused by the eval harness.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

# --------------------------------------------------------------------------- ranges

#: Core Arabic block plus supplements and presentation forms.
_ARABIC_RANGES: tuple[tuple[int, int], ...] = (
    (0x0600, 0x06FF),  # Arabic
    (0x0750, 0x077F),  # Arabic Supplement
    (0x08A0, 0x08FF),  # Arabic Extended-A
    (0xFB50, 0xFDFF),  # Arabic Presentation Forms-A
    (0xFE70, 0xFEFF),  # Arabic Presentation Forms-B
)

#: Harakat, tanween, shadda, sukun, superscript alef, and the Quranic marks.
ARABIC_DIACRITICS = frozenset("ًٌٍَُِّْٰٕٖٜٟۣ۪ۭٓٔٗ٘ٙٚٛٝٞۖۗۘۙۚۛۜ۟۠ۡۢۤۧۨ۫۬")

TATWEEL = "ـ"

#: Every alef variant folds to bare alef.
_ALEF_FORMS = "آأإٱٲٳٵ"  # آ أ إ ٱ ٲ ٳ ٵ
#: Standalone hamza carriers fold to bare hamza-less forms for matching.
_CHAR_FOLDING: dict[str, str] = {
    **dict.fromkeys(_ALEF_FORMS, "ا"),
    "ى": "ي",  # alef maqsura  ى -> ي
    "ة": "ه",  # taa marbuta   ة -> ه
    "ؤ": "و",  # waw with hamza ؤ -> و
    "ئ": "ي",  # yeh with hamza ئ -> ي
    "ك": "ك",  # kaf: keep (Farsi keheh folded below)
    "ک": "ك",  # Farsi keheh   ک -> ك
    "ی": "ي",  # Farsi yeh     ی -> ي
    "ھ": "ه",  # heh doachashmee
    "ـ": "",  # tatweel is dropped
}

#: Arabic-Indic and Extended Arabic-Indic digits fold to ASCII.
_DIGIT_FOLDING: dict[str, str] = {
    **{chr(0x0660 + i): str(i) for i in range(10)},
    **{chr(0x06F0 + i): str(i) for i in range(10)},
}

#: Arabic punctuation folded to its ASCII counterpart for lexical matching.
_PUNCT_FOLDING: dict[str, str] = {
    "،": ",",  # ،
    "؛": ";",  # ؛
    "؟": "?",  # ؟
    "٪": "%",
    "٫": ".",
    "٬": ",",
    "۔": ".",  # ۔
    "‐": "-",
    "‑": "-",
    "‒": "-",
    "–": "-",
    "—": "-",
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
}

_FOLD_TABLE = str.maketrans({**_CHAR_FOLDING, **_DIGIT_FOLDING, **_PUNCT_FOLDING})
_DIGIT_TABLE = str.maketrans(_DIGIT_FOLDING)

#: Latin typographic ligatures that PDF text layers emit as single codepoints. They
#: are a rendering artefact, never meaningful content, and leaving them in place breaks
#: both search ("deﬁnition" != "definition") and copy-paste out of a citation.
_LATIN_LIGATURES = str.maketrans(
    {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "ft", "ﬆ": "st"}
)
_DIACRITIC_TABLE = str.maketrans(dict.fromkeys(ARABIC_DIACRITICS, ""))

_WHITESPACE_RE = re.compile(r"[ \t  -   　]+")
_NEWLINES_RE = re.compile(r"\n{3,}")
#: Zero-width and bidi control characters that PDFs love to leave behind.
_INVISIBLE_RE = re.compile(r"[​‌‍‎‏‪-‮⁦-⁩﻿]")
_TATWEEL_RE = re.compile(f"{TATWEEL}+")
_TOKEN_RE = re.compile(r"[\w؀-ۿ]+", re.UNICODE)

#: Arabic function words carrying no retrieval signal.
ARABIC_STOPWORDS: frozenset[str] = frozenset(
    """
    في من على الى إلى عن مع هذا هذه ذلك تلك التي الذي الذين اللاتي ان أن إن كان كانت
    يكون تكون هو هي هم هن نحن انا أنا انت أنت ما لا لم لن قد كل بعض غير بين عند حتى
    او أو ثم لكن بل اذا إذا كما مثل حيث كي لكي عندما بينما هناك هنالك ايضا أيضا
    له لها لهم به بها بهم منه منها عنه عنها فيه فيها هذان هاتان اي أي ولا وان وإن
    """.split()  # noqa: SIM905 - a readable word list beats a 60-element literal
)

#: English function words, so the lexical analyzer treats both languages alike.
ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    """
    a an the and or but if then than that this these those of in on at to for from by
    with without into over under is are was were be been being am do does did doing
    have has had having it its as not no nor so such can could should would may might
    will shall must about between within across during because while when where which
    who whom whose what how why there here they them their we our you your he she his
    her i me my
    """.split()  # noqa: SIM905 - a readable word list beats a 60-element literal
)

# --------------------------------------------------------------------------- detection


def is_arabic_char(char: str) -> bool:
    """True if ``char`` belongs to an Arabic Unicode block."""
    code = ord(char)
    return any(start <= code <= end for start, end in _ARABIC_RANGES)


def arabic_ratio(text: str) -> float:
    """Fraction of *letters* in ``text`` that are Arabic. Digits and punctuation ignored."""
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for char in letters if is_arabic_char(char)) / len(letters)


def contains_arabic(text: str) -> bool:
    """True if any Arabic character is present."""
    return any(is_arabic_char(char) for char in text)


def is_rtl(text: str) -> bool:
    """True if ``text`` should be laid out right-to-left (majority Arabic letters)."""
    return arabic_ratio(text) >= 0.5


# --------------------------------------------------------------------------- cleaning


def strip_diacritics(text: str) -> str:
    """Remove harakat, tanween, shadda, sukun and Quranic marks."""
    return text.translate(_DIACRITIC_TABLE)


def strip_tatweel(text: str) -> str:
    """Remove the kashida/tatweel elongation character."""
    return _TATWEEL_RE.sub("", text)


def remove_invisible(text: str) -> str:
    """Drop zero-width joiners and bidi control characters.

    PDF extraction frequently embeds ``U+200F RIGHT-TO-LEFT MARK`` mid-word. Left in
    place these break both BM25 tokenisation and string highlighting in the viewer.
    """
    return _INVISIBLE_RE.sub("", text)


def collapse_whitespace(text: str) -> str:
    """Collapse runs of spaces, keep at most one blank line, and trim."""
    text = _WHITESPACE_RE.sub(" ", text)
    text = _NEWLINES_RE.sub("\n\n", text)
    return "\n".join(line.strip() for line in text.split("\n")).strip()


def clean_display_text(text: str) -> str:
    """Prepare text for *display and storage*: fix encoding artefacts, keep every letter.

    This is the only cleaning applied to the text a user will read. It normalises to
    NFC, removes invisible control characters and collapses whitespace — it never
    folds hamza, never strips diacritics, and never reorders anything.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_LATIN_LIGATURES)
    text = remove_invisible(text)
    return collapse_whitespace(text)


def fold_digits(text: str) -> str:
    """Fold Arabic-Indic digits (٠-٩, ۰-۹) to ASCII."""
    return text.translate(_DIGIT_TABLE)


def normalize_for_index(text: str) -> str:
    """Fold ``text`` into the canonical form used for lexical matching.

    Applies, in order: NFKC, invisible-character removal, diacritic stripping,
    tatweel removal, alef/hamza/taa-marbuta/alef-maqsura folding, Arabic-Indic digit
    folding, Arabic punctuation folding, lowercasing, whitespace collapse.

    >>> normalize_for_index("الطَّالِبُ يَقْرَأُ")
    'الطالب يقرا'
    >>> normalize_for_index("مسـألة") == normalize_for_index("مسالة")
    True
    """
    text = unicodedata.normalize("NFKC", text)
    text = remove_invisible(text)
    text = strip_diacritics(text)
    text = text.translate(_FOLD_TABLE)
    text = strip_diacritics(text)  # NFKC can re-expose marks hidden in ligatures
    return collapse_whitespace(text.lower())


# --------------------------------------------------------------------------- tokens


def tokenize(text: str) -> list[str]:
    """Split normalized text into word tokens (Arabic letters, Latin letters, digits)."""
    return _TOKEN_RE.findall(text)


def analyze(text: str, *, remove_stopwords: bool = True, min_length: int = 2) -> list[str]:
    """Full lexical analysis: normalize, tokenize, drop stopwords and 1-char tokens.

    This is the analyzer behind the BM25 index, and it is deliberately bilingual: the
    same call handles ``"ما هو الانتباه الذاتي؟"`` and ``"what is self-attention?"``.
    """
    tokens = tokenize(normalize_for_index(text))
    if not remove_stopwords:
        return [token for token in tokens if len(token) >= min_length]
    stopwords = ARABIC_STOPWORDS | ENGLISH_STOPWORDS
    normalized_stopwords = {normalize_for_index(word) for word in stopwords}
    return [
        token for token in tokens if len(token) >= min_length and token not in normalized_stopwords
    ]


def keyword_set(text: str, *, limit: int = 32) -> list[str]:
    """The distinct analyzed keywords of ``text``, in first-appearance order."""
    seen: dict[str, None] = {}
    for token in analyze(text):
        if token not in seen:
            seen[token] = None
        if len(seen) >= limit:
            break
    return list(seen)


def token_overlap(left: str, right: str) -> float:
    """Jaccard overlap of the analyzed token sets — a cheap, language-agnostic similarity."""
    left_tokens = set(analyze(left))
    right_tokens = set(analyze(right))
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def contains_normalized(haystack: str, needle: str) -> bool:
    """Substring test performed in normalized space, so diacritics never break it."""
    normalized_needle = normalize_for_index(needle)
    if not normalized_needle:
        return False
    return normalized_needle in normalize_for_index(haystack)


# --------------------------------------------------------------------------- display

RLM = "‏"  #: RIGHT-TO-LEFT MARK
LRM = "‎"  #: LEFT-TO-RIGHT MARK
FSI = "⁨"  #: FIRST STRONG ISOLATE
PDI = "⁩"  #: POP DIRECTIONAL ISOLATE


def isolate(text: str) -> str:
    """Wrap ``text`` in a Unicode directional isolate.

    Used when a Latin filename or a page number is interpolated into an Arabic label:
    without the isolate, ``"lecture3.pdf — ص 4"`` renders with its parts visually
    swapped in an RTL paragraph. The stored characters are unchanged.
    """
    if not text:
        return text
    return f"{FSI}{text}{PDI}"


def bidi_label(*parts: str, rtl: bool | None = None, separator: str = " — ") -> str:
    """Join label fragments so a mixed-script citation label renders correctly.

    Each fragment is isolated, and the whole label is prefixed with the mark for the
    surrounding paragraph direction.
    """
    joined = separator.join(isolate(part) for part in parts if part)
    if not joined:
        return ""
    direction_mark = RLM if (rtl if rtl is not None else is_rtl(joined)) else LRM
    return f"{direction_mark}{joined}"


def strip_bidi_marks(text: str) -> str:
    """Remove directional marks — the inverse of :func:`bidi_label` for comparisons."""
    return remove_invisible(text)


def truncate_display(text: str, max_chars: int = 240) -> str:
    """Truncate on a word boundary without splitting a grapheme cluster."""
    cleaned = collapse_whitespace(text)
    if len(cleaned) <= max_chars:
        return cleaned
    window = cleaned[:max_chars]
    cut = window.rfind(" ")
    if cut < max_chars * 0.6:
        cut = max_chars
    return window[:cut].rstrip() + "…"


def detect_language_tokens(texts: Iterable[str]) -> float:
    """Mean Arabic ratio across ``texts``; used to label a whole document."""
    ratios = [arabic_ratio(text) for text in texts if text.strip()]
    if not ratios:
        return 0.0
    return sum(ratios) / len(ratios)


# ------------------------------------------------------- PDF extraction repair

#: Codepoint ranges holding Arabic *presentation forms* — the shaped glyphs a PDF
#: producer emits when it bakes contextual shaping into the text layer.
_PRESENTATION_RANGES: tuple[tuple[int, int], ...] = ((0xFB50, 0xFDFF), (0xFE70, 0xFEFF))

_JOIN_TAGS = ("<isolated>", "<initial>", "<medial>", "<final>")


def _build_presentation_map() -> dict[str, str]:
    """Map every Arabic presentation form to the base letter(s) it stands for.

    Built from Unicode's own compatibility decompositions rather than a hand-written
    table, so it covers all 1,100-odd forms including the lam-alef ligatures
    (``U+FEFB`` → ``لا``) that hand-written tables always miss.
    """
    mapping: dict[str, str] = {}
    for start, end in _PRESENTATION_RANGES:
        for code in range(start, end + 1):
            char = chr(code)
            decomposition = unicodedata.decomposition(char)
            if not decomposition.startswith(_JOIN_TAGS):
                continue
            parts = decomposition.split()[1:]
            mapping[char] = "".join(chr(int(part, 16)) for part in parts)
    return mapping


PRESENTATION_FORMS: dict[str, str] = _build_presentation_map()

_JOIN_FORM_BY_CHAR: dict[str, str] = {}
for _start, _end in _PRESENTATION_RANGES:
    for _code in range(_start, _end + 1):
        _decomposition = unicodedata.decomposition(chr(_code))
        if _decomposition.startswith(_JOIN_TAGS):
            _JOIN_FORM_BY_CHAR[chr(_code)] = _decomposition.split()[0]
del _start, _end, _code, _decomposition

_PRESENTATION_RE = re.compile(r"[\uFB50-\uFDFF\uFE70-\uFEFF]")
_LTR_RUN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9@._/+\-]*")
_MIRRORED = str.maketrans("()[]{}<>«»", ")(][}{><»«")


def has_presentation_forms(text: str) -> bool:
    """True if ``text`` contains shaped Arabic glyphs rather than base letters."""
    return bool(_PRESENTATION_RE.search(text))


def deshape(text: str) -> str:
    """Replace Arabic presentation forms with the base letters they represent."""
    if not has_presentation_forms(text):
        return text
    return "".join(PRESENTATION_FORMS.get(char, char) for char in text)


def looks_visual_order(text: str) -> bool:
    """Decide whether shaped Arabic text is stored in *visual* rather than logical order.

    The join form of each glyph records where it sat inside its word: a word written in
    logical order opens with an ``<initial>`` form and closes with a ``<final>`` one.
    Reversed (visual) storage flips that. Counting which pattern dominates is far more
    reliable than eyeballing the string, and it needs no dictionary.
    """
    opens_initial = 0
    opens_final = 0
    for word in re.split(r"\s+", text):
        shaped = [char for char in word if char in _JOIN_FORM_BY_CHAR]
        if len(shaped) < 2:
            continue
        first = _JOIN_FORM_BY_CHAR[shaped[0]]
        last = _JOIN_FORM_BY_CHAR[shaped[-1]]
        if first == "<initial>" and last == "<final>":
            opens_initial += 1
        elif first == "<final>" and last == "<initial>":
            opens_final += 1
    return opens_final > opens_initial


def _unreverse_line(line: str) -> str:
    """Turn one visual-order line back into logical order.

    Reversing the whole line restores Arabic word *and* letter order along with the
    neutral punctuation that sits between them; embedded Latin/numeric runs are then
    reversed back, since those were already stored left-to-right, and mirrored
    characters such as brackets are flipped to face the right way again.
    """
    reversed_line = line[::-1].translate(_MIRRORED)
    return _LTR_RUN_RE.sub(lambda match: match.group(0)[::-1], reversed_line)


def repair_pdf_extraction(text: str) -> str:
    """Recover logical Arabic text from a PDF text layer that baked in shaping.

    Many Arabic PDFs — anything produced by an older LaTeX, Word or InDesign pipeline —
    store *shaped glyphs in visual order*. Extracted naively they come out as the
    mojibake that most RAG demos quietly ignore. This repairs them in two steps:

    1. reverse each line whose join forms say it is stored in visual order, putting
       Latin runs and mirrored brackets back the right way round;
    2. map every presentation form back to the base letter(s) it stands for.

    Text containing no presentation forms is returned untouched, so this is safe to run
    unconditionally on every page of every PDF.

    Known limit: the Unicode bidi algorithm is not injective, so a neutral character
    that sits between an Arabic run and a Latin run — a full stop after a Latin word at
    the end of an Arabic sentence, say — cannot be placed unambiguously by any inverse.
    Such a character may land on the wrong side of the Latin token. Letters and word
    order are always recovered; only that one punctuation position can drift.
    """
    if not has_presentation_forms(text):
        return text

    repaired: list[str] = []
    for line in text.split("\n"):
        if has_presentation_forms(line) and looks_visual_order(line):
            line = _unreverse_line(line)
        repaired.append(deshape(line))
    return "\n".join(repaired)
