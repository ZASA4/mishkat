"""Server-Sent Events framing.

SSE rather than WebSockets: the answer stream is one-way, it has to survive a proxy,
and it reconnects for free. The framing rules that actually matter in practice are the
awkward ones — a payload containing a newline must have every line prefixed with
``data:``, and a stream through nginx needs an explicit anti-buffering header or the
client sees nothing until the response ends.
"""

from __future__ import annotations

import json
from typing import Any

#: Headers that keep a stream flowing through proxies and browsers.
SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def format_event(event: str, data: Any, *, event_id: str | None = None) -> str:
    """Render one SSE frame.

    ``data`` is JSON-encoded with ``ensure_ascii=False`` so Arabic travels as UTF-8
    rather than as escape sequences — which keeps the payload roughly a third of the
    size and keeps it readable in devtools.
    """
    payload = json.dumps(data, ensure_ascii=False, default=str)
    lines = [f"event: {event}"]
    if event_id is not None:
        lines.append(f"id: {event_id}")
    lines.extend(f"data: {line}" for line in payload.split("\n"))
    return "\n".join(lines) + "\n\n"


def comment(text: str) -> str:
    """An SSE comment frame, used as a keep-alive that clients ignore."""
    return f": {text}\n\n"
