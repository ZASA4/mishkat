"""Anki `.apkg` export.

Anki is where spaced repetition actually happens for most students, so a deck that
cannot leave Mishkat is a deck that will not be reviewed. `genanki` writes the
SQLite-in-a-zip format Anki imports.

Two details that decide whether the export is usable rather than merely valid:

* **Stable ids.** The model id, deck id and every note's GUID are derived from content
  hashes, so re-exporting an updated deck *updates* the existing notes in Anki instead
  of duplicating them. Random ids — genanki's own suggestion — produce a second copy of
  every card on the second import.
* **Real RTL.** Arabic cards get `dir="rtl"` and a right-aligned template. Without it
  Anki renders Arabic left-aligned with punctuation in the wrong place, which is exactly
  the mojibake-adjacent sloppiness this project exists to avoid.
"""

from __future__ import annotations

import hashlib
import html
import zipfile
from pathlib import Path

import genanki

from mishkat.observability import get_logger
from mishkat.schemas import Flashcard, Language

log = get_logger(__name__)

#: genanki wants 31-bit ids. Deriving them from a hash keeps them stable across runs.
_ID_MASK = (1 << 31) - 1

CARD_CSS = """
.card {
  font-family: -apple-system, "Segoe UI", "Noto Naskh Arabic", "Geeza Pro", sans-serif;
  font-size: 20px;
  line-height: 1.7;
  text-align: center;
  color: #14202e;
  background: #fbfcfd;
  padding: 18px;
}
.card.rtl { direction: rtl; text-align: right; }
.question { font-weight: 600; }
.answer { margin-top: 10px; }
.source {
  margin-top: 20px;
  padding-top: 10px;
  border-top: 1px solid #dde3e9;
  font-size: 13px;
  color: #5c6b7a;
  direction: ltr;
  text-align: center;
}
"""

FRONT_TEMPLATE = '<div class="card {{Direction}}"><div class="question">{{Front}}</div></div>'
BACK_TEMPLATE = (
    '<div class="card {{Direction}}">'
    '<div class="question">{{Front}}</div><hr>'
    '<div class="answer">{{Back}}</div>'
    '<div class="source">{{Source}}</div>'
    "</div>"
)


class AnkiExportError(RuntimeError):
    """The deck could not be written."""


def stable_id(seed: str) -> int:
    """A deterministic 31-bit id derived from ``seed``."""
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & _ID_MASK


def _model(deck_name: str) -> genanki.Model:
    """The note type. Its id is derived from the deck name so it is stable per deck."""
    return genanki.Model(
        stable_id(f"mishkat-model::{deck_name}"),
        "Mishkat Bilingual Card",
        fields=[
            {"name": "Front"},
            {"name": "Back"},
            {"name": "Source"},
            {"name": "Direction"},
        ],
        templates=[{"name": "Recall", "qfmt": FRONT_TEMPLATE, "afmt": BACK_TEMPLATE}],
        css=CARD_CSS,
    )


class _StableNote(genanki.Note):  # type: ignore[misc]  # genanki ships no type stubs
    """A note whose GUID comes from its content, so re-export updates rather than duplicates."""

    @property
    def guid(self) -> str:
        guid: str = genanki.guid_for(self.fields[0], self.fields[2])
        return guid


def _source_line(card: Flashcard) -> str:
    parts = [part for part in (card.source_title, card.locator_label) if part]
    label = " — ".join(parts) if parts else Path(card.source_path).name
    return html.escape(label)


def export_deck(cards: list[Flashcard], path: Path, *, deck_name: str = "Mishkat") -> Path:
    """Write ``cards`` to an Anki package at ``path``."""
    if not cards:
        raise AnkiExportError("refusing to export an empty deck")

    deck = genanki.Deck(stable_id(f"mishkat-deck::{deck_name}"), deck_name)
    model = _model(deck_name)

    for card in cards:
        direction = "rtl" if card.language is Language.ARABIC else "ltr"
        deck.add_note(
            _StableNote(
                model=model,
                fields=[
                    html.escape(card.front),
                    html.escape(card.back),
                    _source_line(card),
                    direction,
                ],
                tags=[tag.replace(" ", "_") for tag in card.tags if tag],
            )
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        genanki.Package(deck).write_to_file(str(path))
    except (OSError, ValueError) as exc:
        raise AnkiExportError(f"could not write {path}: {exc}") from exc

    log.info("anki.exported", path=str(path), cards=len(cards), deck=deck_name)
    return path


def validate_package(path: Path) -> dict[str, int | str]:
    """Confirm an exported package is a real, importable Anki deck.

    Checks the zip container and the SQLite collection inside it, and counts the notes
    actually written. Used by the test suite, because "the file exists" is not the same
    claim as "Anki will open it".
    """
    if not path.is_file():
        raise AnkiExportError(f"no package at {path}")
    if not zipfile.is_zipfile(path):
        raise AnkiExportError(f"{path} is not a zip archive")

    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        collections = names & {"collection.anki2", "collection.anki21", "collection.anki21b"}
        if not collections:
            raise AnkiExportError(f"{path} contains no Anki collection (found {sorted(names)})")
        collection_name = sorted(collections)[-1]
        payload = archive.read(collection_name)

    if not payload.startswith(b"SQLite format 3\x00") and collection_name != "collection.anki21b":
        raise AnkiExportError(f"{collection_name} inside {path} is not a SQLite database")

    import sqlite3
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".anki2", delete=False) as handle:
        handle.write(payload)
        temporary = Path(handle.name)
    try:
        connection = sqlite3.connect(temporary)
        try:
            notes = int(connection.execute("SELECT count(*) FROM notes").fetchone()[0])
            cards = int(connection.execute("SELECT count(*) FROM cards").fetchone()[0])
        finally:
            connection.close()
    except sqlite3.DatabaseError as exc:
        raise AnkiExportError(f"the collection inside {path} is not readable: {exc}") from exc
    finally:
        temporary.unlink(missing_ok=True)

    return {
        "collection": collection_name,
        "notes": notes,
        "cards": cards,
        "bytes": path.stat().st_size,
    }
