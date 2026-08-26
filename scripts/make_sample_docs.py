#!/usr/bin/env python3
"""Render the bilingual sample corpus into real course files.

Mishkat has to be demo-able and evaluable on a clean machine with nobody's private
lecture notes, so this script materialises the course in ``scripts/corpus_content.py``
into the exact file formats the ingestion pipeline supports:

===================================  ========  ====================================
file                                 language  provenance path it exercises
===================================  ========  ====================================
``01_…pdf`` ``02_…pdf``              English   PDF text layer → page + bounding box
``03_…pptx``  ``06_…pptx``           EN / AR   slide number
``04_…md``    ``08_…md``             EN / AR   markdown heading sections
``05_…docx``  ``07_…docx``           EN / AR   document sections
``09_…pdf`` (scanned, image-only)    Arabic    OCR fallback → page + word boxes
``10_…m4a``   ``11_…m4a``            EN / AR   speech transcript → timestamps
===================================  ========  ====================================

Run it with ``make sample-docs``. Generated files are committed to the repository, so
a fresh clone and CI both work without regenerating anything; re-running is idempotent.
"""

from __future__ import annotations

import argparse
import html
import io
import shutil
import subprocess
import sys
from pathlib import Path

import pymupdf
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor
from pptx import Presentation
from pptx.dml.color import RGBColor as PptxColor
from pptx.util import Inches
from pptx.util import Pt as PptxPt

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from corpus_content import (
    ARABIC_NLP_AR,
    AUDIO_SCRIPTS,
    EMBEDDINGS_EN,
    ETHICS_AR,
    EVALUATION_EN,
    INTRO_ML_AR,
    INTRO_ML_EN,
    LINEAR_MODELS_EN,
    METRICS_AR,
    NEURAL_NETWORKS_AR,
    NEURAL_NETWORKS_EN,
    RAG_EN,
    TRANSFORMERS_AR,
    TRANSFORMERS_EN,
    TREES_EN,
    UNSUPERVISED_AR,
    AudioScript,
    Lecture,
)

from mishkat.arabic import strip_diacritics

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "sample_docs"

INK = "#14202e"
ACCENT = "#1f7a6c"
MUTED = "#5c6b7a"


# --------------------------------------------------------------------------- PDF


def _lecture_html(lecture: Lecture, *, for_scan: bool) -> str:
    """Build the printable HTML for a lecture.

    ``for_scan`` strips tashkeel, because Tesseract's Arabic model is measurably less
    accurate on fully vocalised text and printed lecture handouts rarely carry it.
    """

    def prepare(text: str) -> str:
        return html.escape(strip_diacritics(text) if for_scan else text)

    direction = "rtl" if lecture.is_arabic else "ltr"
    align = "right" if lecture.is_arabic else "left"
    family = "sans-serif"

    parts = [
        f'<div style="direction:{direction};text-align:{align};font-family:{family};color:{INK}">',
        f'<div style="font-size:9px;color:{MUTED};letter-spacing:1px">'
        f"{prepare(lecture.course)}</div>",
        f'<div style="font-size:23px;font-weight:bold;margin-top:6px">{prepare(lecture.title)}</div>',
        f'<div style="font-size:11px;color:{ACCENT};margin-top:3px">{prepare(lecture.subtitle)}</div>',
        f'<div style="font-size:9px;color:{MUTED};margin-top:3px;margin-bottom:14px">'
        f"{prepare(lecture.lecturer)}</div>",
    ]
    for section in lecture.sections:
        parts.append(
            f'<div style="font-size:14px;font-weight:bold;color:{ACCENT};'
            f'margin-top:16px;margin-bottom:6px">{prepare(section.heading)}</div>'
        )
        for paragraph in section.paragraphs:
            parts.append(
                f'<div style="font-size:12px;line-height:1.95;margin-bottom:11px">'
                f"{prepare(paragraph)}</div>"
            )
        for bullet in section.bullets:
            parts.append(
                f'<div style="font-size:12px;line-height:1.9;margin-{align}:18px;'
                f'margin-bottom:4px">• {prepare(bullet)}</div>'
            )
    parts.append("</div>")
    return "".join(parts)


def _paginate(lecture: Lecture, *, for_scan: bool) -> pymupdf.Document:
    """Lay the lecture out over as many A4 pages as it needs."""
    page_rect = pymupdf.paper_rect("a4")
    content_rect = pymupdf.Rect(
        page_rect.x0 + 72, page_rect.y0 + 68, page_rect.x1 - 72, page_rect.y1 - 66
    )

    story = pymupdf.Story(html=_lecture_html(lecture, for_scan=for_scan))
    buffer = io.BytesIO()
    writer = pymupdf.DocumentWriter(buffer)
    more = True
    while more:
        device = writer.begin_page(page_rect)
        more, _ = story.place(content_rect)
        story.draw(device)
        writer.end_page()
    writer.close()

    doc: pymupdf.Document = pymupdf.open("pdf", buffer.getvalue())
    _stamp_footers(doc, lecture)
    return doc


def _stamp_footers(doc: pymupdf.Document, lecture: Lecture) -> None:
    """Draw a rule and a page number on every page — real handouts have them."""
    for index, page in enumerate(doc, start=1):
        rect = page.rect
        page.draw_line(
            pymupdf.Point(56, rect.height - 44),
            pymupdf.Point(rect.width - 56, rect.height - 44),
            color=(0.82, 0.85, 0.88),
            width=0.6,
        )
        label = f"{lecture.course}  ·  {index}"
        page.insert_text(
            pymupdf.Point(56, rect.height - 30),
            label,
            fontsize=7.5,
            fontname="helv",
            color=(0.36, 0.42, 0.48),
        )


def render_pdf(lecture: Lecture, path: Path) -> Path:
    """Write a normal, text-layer PDF."""
    doc = _paginate(lecture, for_scan=False)
    doc.set_metadata(
        {"title": lecture.title, "author": lecture.lecturer, "subject": lecture.course}
    )
    doc.save(path, garbage=4, deflate=True)
    doc.close()
    return path


def render_scanned_pdf(lecture: Lecture, path: Path, *, dpi: int = 165) -> Path:
    """Write an image-only PDF — no text layer at all, so ingestion must OCR it.

    This is what a photocopied handout looks like to a parser, and it is the only
    honest way to exercise the OCR path in the demo corpus.
    """
    source = _paginate(lecture, for_scan=True)
    scanned = pymupdf.open()
    for page in source:
        pixmap = page.get_pixmap(dpi=dpi)
        image_page = scanned.new_page(width=page.rect.width, height=page.rect.height)
        image_page.insert_image(image_page.rect, stream=pixmap.tobytes("jpeg", jpg_quality=82))
    source.close()
    scanned.set_metadata({"title": lecture.title, "author": lecture.lecturer})
    scanned.save(path, garbage=4, deflate=True)
    scanned.close()
    return path


# -------------------------------------------------------------------------- PPTX


def _set_pptx_rtl(paragraph: object, rtl: bool) -> None:
    """Mark a PowerPoint paragraph right-to-left. python-pptx has no API for this."""
    if not rtl:
        return
    element = paragraph._p  # the only route to the a:pPr element python-pptx does not expose
    properties = element.get_or_add_pPr()
    properties.set("rtl", "1")
    properties.set("algn", "r")


def render_pptx(lecture: Lecture, path: Path) -> Path:
    """Write a slide deck: one title slide plus one slide per section."""
    presentation = Presentation()
    presentation.slide_width = Inches(13.333)
    presentation.slide_height = Inches(7.5)

    title_slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    box = title_slide.shapes.add_textbox(Inches(0.9), Inches(2.3), Inches(11.5), Inches(3.0))
    frame = box.text_frame
    frame.word_wrap = True

    heading = frame.paragraphs[0]
    heading.text = lecture.title
    heading.runs[0].font.size = PptxPt(40)
    heading.runs[0].font.bold = True
    heading.runs[0].font.color.rgb = PptxColor(0x14, 0x20, 0x2E)
    _set_pptx_rtl(heading, lecture.is_arabic)

    for text, size, colour in (
        (lecture.subtitle, 20, (0x1F, 0x7A, 0x6C)),
        (f"{lecture.course}  ·  {lecture.lecturer}", 14, (0x5C, 0x6B, 0x7A)),
    ):
        paragraph = frame.add_paragraph()
        paragraph.text = text
        paragraph.runs[0].font.size = PptxPt(size)
        paragraph.runs[0].font.color.rgb = PptxColor(*colour)
        _set_pptx_rtl(paragraph, lecture.is_arabic)

    for section in lecture.sections:
        slide = presentation.slides.add_slide(presentation.slide_layouts[6])

        header = slide.shapes.add_textbox(Inches(0.7), Inches(0.5), Inches(12.0), Inches(1.0))
        header_paragraph = header.text_frame.paragraphs[0]
        header_paragraph.text = section.heading
        header_paragraph.runs[0].font.size = PptxPt(30)
        header_paragraph.runs[0].font.bold = True
        header_paragraph.runs[0].font.color.rgb = PptxColor(0x1F, 0x7A, 0x6C)
        _set_pptx_rtl(header_paragraph, lecture.is_arabic)

        body = slide.shapes.add_textbox(Inches(0.7), Inches(1.7), Inches(12.0), Inches(5.2))
        body_frame = body.text_frame
        body_frame.word_wrap = True
        first = True
        for text in (*section.paragraphs, *(f"• {bullet}" for bullet in section.bullets)):
            paragraph = body_frame.paragraphs[0] if first else body_frame.add_paragraph()
            first = False
            paragraph.text = text
            paragraph.runs[0].font.size = PptxPt(15)
            paragraph.runs[0].font.color.rgb = PptxColor(0x14, 0x20, 0x2E)
            paragraph.space_after = PptxPt(10)
            _set_pptx_rtl(paragraph, lecture.is_arabic)

    presentation.save(path)
    return path


# -------------------------------------------------------------------------- DOCX


def _set_docx_rtl(paragraph: object, rtl: bool) -> None:
    """Mark a Word paragraph (and its runs) right-to-left."""
    if not rtl:
        return
    properties = paragraph.paragraph_format.element.get_or_add_pPr()  # type: ignore[attr-defined]
    bidi = properties.makeelement(qn("w:bidi"), {})
    properties.append(bidi)
    for run in paragraph.runs:  # type: ignore[attr-defined]
        run_properties = run._r.get_or_add_rPr()  # python-docx exposes no public RTL API
        run_properties.append(run_properties.makeelement(qn("w:rtl"), {}))


def render_docx(lecture: Lecture, path: Path) -> Path:
    """Write a Word document with real heading styles, so sections are detectable."""
    document = Document()
    normal = document.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)

    title = document.add_heading(lecture.title, level=0)
    _set_docx_rtl(title, lecture.is_arabic)

    subtitle = document.add_paragraph(lecture.subtitle)
    subtitle.runs[0].font.color.rgb = RGBColor(0x1F, 0x7A, 0x6C)
    subtitle.runs[0].font.size = Pt(12)
    _set_docx_rtl(subtitle, lecture.is_arabic)

    byline = document.add_paragraph(f"{lecture.course} · {lecture.lecturer}")
    byline.runs[0].font.color.rgb = RGBColor(0x5C, 0x6B, 0x7A)
    byline.runs[0].font.size = Pt(9)
    _set_docx_rtl(byline, lecture.is_arabic)

    for section in lecture.sections:
        heading = document.add_heading(section.heading, level=1)
        _set_docx_rtl(heading, lecture.is_arabic)
        for text in section.paragraphs:
            paragraph = document.add_paragraph(text)
            paragraph.alignment = (
                WD_ALIGN_PARAGRAPH.RIGHT if lecture.is_arabic else WD_ALIGN_PARAGRAPH.JUSTIFY
            )
            _set_docx_rtl(paragraph, lecture.is_arabic)
        for bullet in section.bullets:
            paragraph = document.add_paragraph(bullet, style="List Bullet")
            _set_docx_rtl(paragraph, lecture.is_arabic)

    document.save(path)
    return path


# ---------------------------------------------------------------------- Markdown


def render_markdown(lecture: Lecture, path: Path) -> Path:
    """Write a Markdown file with ATX headings and a small YAML front matter block."""
    lines = [
        "---",
        f'title: "{lecture.title}"',
        f'course: "{lecture.course}"',
        f'lecturer: "{lecture.lecturer}"',
        f"language: {lecture.language}",
        "---",
        "",
        f"# {lecture.title}",
        "",
        f"*{lecture.subtitle}*",
        "",
    ]
    for section in lecture.sections:
        lines += [f"## {section.heading}", ""]
        for paragraph in section.paragraphs:
            lines += [paragraph, ""]
        if section.bullets:
            lines += [f"- {bullet}" for bullet in section.bullets]
            lines.append("")
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return path


# ------------------------------------------------------------------------- audio


class AudioUnavailableError(RuntimeError):
    """Raised when neither `say` nor `ffmpeg` is available to synthesise audio."""


def render_audio(script: AudioScript, path: Path) -> Path:
    """Synthesise a spoken lecture with the macOS `say` engine, then encode to m4a.

    Real speech (rather than a tone) is what makes the transcript, and therefore the
    timestamp provenance, meaningful. The generated files are committed, so Linux
    machines and CI never need a speech engine.
    """
    say = shutil.which("say")
    ffmpeg = shutil.which("ffmpeg")
    if say is None or ffmpeg is None:
        raise AudioUnavailableError(
            "`say` (macOS) and `ffmpeg` are both required to synthesise sample audio; "
            "the generated .m4a files are committed to the repository, so this step is "
            "only needed when regenerating them."
        )

    text = "\n\n".join(script.paragraphs)
    aiff = path.with_suffix(".aiff")
    subprocess.run(
        [say, "-v", script.voice, "-r", "168", "-o", str(aiff), text],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(aiff),
            "-c:a",
            "aac",
            "-b:a",
            "48k",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    aiff.unlink()
    return path


# -------------------------------------------------------------------------- main

#: Which lecture is rendered into which format. Chosen so that every parser and every
#: locator kind in the product is covered by at least one Arabic and one English file.
PLAN: tuple[tuple[Lecture, str], ...] = (
    (INTRO_ML_EN, "pdf"),
    (LINEAR_MODELS_EN, "pdf"),
    (NEURAL_NETWORKS_EN, "pptx"),
    (TRANSFORMERS_EN, "md"),
    (EVALUATION_EN, "docx"),
    (INTRO_ML_AR, "pptx"),
    (NEURAL_NETWORKS_AR, "docx"),
    (TRANSFORMERS_AR, "md"),
    (ARABIC_NLP_AR, "scanned-pdf"),
    (TREES_EN, "pdf"),
    (EMBEDDINGS_EN, "docx"),
    (RAG_EN, "md"),
    (UNSUPERVISED_AR, "pptx"),
    (ETHICS_AR, "docx"),
    (METRICS_AR, "md"),
)

RENDERERS = {
    "pdf": (render_pdf, ".pdf"),
    "scanned-pdf": (render_scanned_pdf, ".pdf"),
    "pptx": (render_pptx, ".pptx"),
    "docx": (render_docx, ".docx"),
    "md": (render_markdown, ".md"),
}


def build(out_dir: Path, *, with_audio: bool = True) -> list[Path]:
    """Render the whole corpus into ``out_dir`` and return the files written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for lecture, kind in PLAN:
        renderer, suffix = RENDERERS[kind]
        target = out_dir / f"{lecture.slug}{suffix}"
        written.append(renderer(lecture, target))
        print(f"  ✓ {target.name:46} {kind:12} {target.stat().st_size / 1024:8.1f} KiB")

    if with_audio:
        for script in AUDIO_SCRIPTS:
            target = out_dir / f"{script.slug}.m4a"
            try:
                written.append(render_audio(script, target))
            except (AudioUnavailableError, subprocess.CalledProcessError) as exc:
                print(f"  · skipped {target.name}: {exc}", file=sys.stderr)
            else:
                print(f"  ✓ {target.name:46} {'audio':12} {target.stat().st_size / 1024:8.1f} KiB")

    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    parser.add_argument("--no-audio", action="store_true", help="skip speech synthesis")
    args = parser.parse_args()

    print(f"Rendering the sample corpus into {args.out}/")
    written = build(args.out, with_audio=not args.no_audio)
    total = sum(path.stat().st_size for path in written) / 1024
    print(f"\n{len(written)} files · {total:.1f} KiB total")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
