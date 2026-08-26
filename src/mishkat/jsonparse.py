"""Tolerant JSON extraction from model output.

Small instruct models are asked for JSON throughout this codebase — flashcards, quizzes,
mind maps, the eval dataset — and they decorate it in a small number of predictable ways:
a markdown fence, a sentence of preamble, a closing "let me know if you need more", a
trailing comma, single-quoted keys. Every call site needs the same tolerance, so it lives
here rather than being reimplemented four times with four different sets of bugs.

The tolerance is deliberately bounded. Two repairs are attempted — trailing commas and
single-quoted keys — and anything else is allowed to fail, because silently "fixing"
arbitrary malformed output is how you end up with quietly wrong data.
"""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE_RE = re.compile(r"```(?:json)?", re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([\]}])")
_SINGLE_QUOTED_KEY_RE = re.compile(r"([{,]\s*)'([^']+)'(\s*:)")


def extract_json_array(raw: str) -> str | None:
    """Find the first balanced JSON array in ``raw``, ignoring surrounding prose.

    Scanning for a balanced bracket run beats a greedy ``\\[.*\\]`` regex, which happily
    swallows a stray ``]`` from the sentence after the array — a real failure observed
    on "Let me know [if] you need more".
    """
    text = _FENCE_RE.sub("", raw)
    depth = 0
    start = -1
    in_string = False
    escaped = False

    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "[":
            if depth == 0:
                start = index
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0 and start >= 0:
                return text[start : index + 1]
    return None


def repair_json(text: str) -> str:
    """Fix the two malformations a 7B model actually produces."""
    return _SINGLE_QUOTED_KEY_RE.sub(r'\1"\2"\3', _TRAILING_COMMA_RE.sub(r"\1", text))


def parse_json_objects(raw: str) -> list[dict[str, Any]]:
    """Extract a list of JSON objects from a model response, or an empty list.

    Never raises: a model that returns prose instead of JSON is an expected outcome that
    the caller handles by retrying or skipping, not an exceptional one.
    """
    extracted = extract_json_array(raw)
    if extracted is None:
        return []

    for attempt in (extracted, repair_json(extracted)):
        try:
            payload = json.loads(attempt)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        return []
    return []
