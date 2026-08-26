"""Token estimation shared by the chunker, the context budgeter and the eval harness.

Mishkat deliberately does **not** load a tokenizer to count tokens. The chunker runs
before any model is loaded (and in CI, where no model exists at all), so it needs a
counter that is fast, dependency-free and deterministic. The estimator below is
calibrated per script: Arabic text costs noticeably more BPE tokens per character than
English on multilingual vocabularies, so counting ``len(text) / 4`` — the usual English
rule of thumb — would under-count Arabic chunks by roughly 40% and silently produce
oversized passages.

Accuracy target: within ~15% of a real multilingual BPE count, which is well inside the
tolerance of a 600–900 token chunk window.
"""

from __future__ import annotations

import re

from mishkat.arabic import arabic_ratio

#: Average characters per token for Latin script on a multilingual BPE vocabulary.
LATIN_CHARS_PER_TOKEN = 4.1
#: Average characters per token for Arabic script on the same vocabulary. Arabic
#: words are short but the vocabulary fragments them heavily, so this is much lower.
ARABIC_CHARS_PER_TOKEN = 2.6

_WORD_RE = re.compile(r"\S+")
_SENTENCE_END = re.compile(r"(?<=[.!?۔؟…])\s+|(?<=[.!?۔؟…])$|(?<=\n)")


def estimate_tokens(text: str) -> int:
    """Estimate the BPE token count of ``text``, blending Latin and Arabic rates.

    >>> estimate_tokens("")
    0
    >>> estimate_tokens("hello world") > 0
    True
    """
    if not text:
        return 0
    ratio = arabic_ratio(text)
    chars_per_token = ARABIC_CHARS_PER_TOKEN * ratio + LATIN_CHARS_PER_TOKEN * (1.0 - ratio)
    stripped = len(text.replace(" ", "")) + text.count(" ") * 0.5
    return max(1, round(stripped / chars_per_token))


def count_words(text: str) -> int:
    """Whitespace-delimited word count."""
    return len(_WORD_RE.findall(text))


def split_sentences(text: str) -> list[str]:
    """Split into sentences on Latin *and* Arabic terminators (``؟``, ``۔``).

    Falls back to the whole string when no terminator is present, so a heading or a
    slide bullet is never lost.
    """
    if not text.strip():
        return []
    parts = [part.strip() for part in _SENTENCE_END.split(text) if part and part.strip()]
    return parts or [text.strip()]


def split_sentences_with_spans(text: str) -> list[tuple[int, int]]:
    """Sentence boundaries as ``(start, end)`` offsets into ``text``.

    The chunker needs offsets rather than strings: a citation has to point back at the
    exact character range of the source unit, and re-finding a sentence by substring
    search breaks the moment the same sentence occurs twice.
    """
    if not text.strip():
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        end = match.start()
        if end > start and text[start:end].strip():
            spans.append((start, end))
        start = match.end()
    if start < len(text) and text[start:].strip():
        spans.append((start, len(text)))
    return spans or [(0, len(text))]


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Trim ``text`` so its estimated token count fits ``max_tokens``, on a word boundary."""
    if max_tokens <= 0:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    ratio = arabic_ratio(text)
    chars_per_token = ARABIC_CHARS_PER_TOKEN * ratio + LATIN_CHARS_PER_TOKEN * (1.0 - ratio)
    budget = int(max_tokens * chars_per_token)
    window = text[:budget]
    cut = window.rfind(" ")
    return (window[:cut] if cut > budget * 0.5 else window).rstrip()
