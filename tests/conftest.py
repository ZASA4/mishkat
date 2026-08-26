"""Shared pytest fixtures.

Tests never download models and never need a network. The deterministic hashing
embedder (``MISHKAT_EMBEDDING_MODEL=hash-test``) keeps the retrieval pipeline
fully exercised in CI.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

os.environ.setdefault("MISHKAT_EMBEDDING_MODEL", "hash-test")
os.environ.setdefault("MISHKAT_RERANK_ENABLED", "false")
os.environ.setdefault("MISHKAT_LLM_PROVIDER", "echo-test")

from mishkat.config import Settings, reset_settings_cache

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
FIXTURES_DIR = TESTS_DIR / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES_DIR


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def settings(tmp_path: Path) -> Iterator[Settings]:
    """Settings pointed at an isolated temp data dir."""
    reset_settings_cache()
    cfg = Settings(
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        corpus_dir=tmp_path / "corpus",
        embedding_model="hash-test",
        rerank_enabled=False,
        llm_provider="echo-test",
    )
    cfg.ensure_dirs()
    cfg.corpus_dir.mkdir(parents=True, exist_ok=True)
    yield cfg
    reset_settings_cache()


# --------------------------------------------------------------- generated fixtures
#
# Test fixtures are *built* rather than committed as binaries: a checked-in PDF tells
# you nothing about which page a sentence is on, whereas a generated one lets the test
# assert "this exact sentence is on page 2" and mean it.


@pytest.fixture(scope="session")
def fixture_pdf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A three-page PDF whose page contents are known exactly."""
    import pymupdf

    path = tmp_path_factory.mktemp("pdf") / "three_pages.pdf"
    body = (
        "Scaled dot-product attention computes the softmax of Q times K transpose",
        "divided by the square root of d_k, and multiplies the result by V. Without",
        "that division the dot products grow with dimension, the softmax saturates,",
        "and the gradient vanishes. Multi-head attention runs eight heads in parallel",
        "over sixty-four dimensions each and concatenates the results.",
    )
    document = pymupdf.open()
    for number in range(1, 4):
        page = document.new_page()
        page.insert_text((72, 100), f"Page marker {number}", fontsize=14, fontname="helv")
        page.insert_text(
            (72, 130),
            f"Self-attention on page {number} costs quadratic time.",
            fontsize=11,
            fontname="helv",
        )
        for offset, line in enumerate(body):
            page.insert_text((72, 160 + offset * 18), line, fontsize=10, fontname="helv")
    document.set_metadata({"title": "Three Page Fixture"})
    document.save(path)
    document.close()
    return path


@pytest.fixture(scope="session")
def fixture_pptx(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A four-slide deck with a known Arabic slide and speaker notes."""
    from pptx import Presentation
    from pptx.util import Inches

    path = tmp_path_factory.mktemp("pptx") / "deck.pptx"
    presentation = Presentation()
    contents = [
        ("Course Overview", "This deck introduces the syllabus."),
        ("Gradient Descent", "The learning rate alpha controls the step size."),
        ("الانتباه الذاتي", "الانتباه الذاتي يربط كل رمز بكل رمز آخر."),
        ("Summary", "Revise the three paradigms before the exam."),
    ]
    for index, (title, body) in enumerate(contents):
        slide = presentation.slides.add_slide(presentation.slide_layouts[5])
        slide.shapes.title.text = title
        box = slide.shapes.add_textbox(Inches(1), Inches(2), Inches(8), Inches(2))
        box.text_frame.text = body
        if index == 1:
            slide.notes_slide.notes_text_frame.text = "Mention that Adam defaults to 0.001."
    presentation.save(path)
    return path


@pytest.fixture(scope="session")
def fixture_docx(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A Word document with three real headings and one table."""
    from docx import Document

    path = tmp_path_factory.mktemp("docx") / "notes.docx"
    document = Document()
    document.add_heading("Evaluation Notes", level=0)
    for heading, body in (
        ("Precision and Recall", "Precision is TP over TP plus FP."),
        ("مقاييس الاسترجاع", "الاستدعاء عند ك هو نسبة الاستعلامات الناجحة."),
        ("Refusal", "A system that never refuses has hidden hallucination."),
    ):
        document.add_heading(heading, level=1)
        document.add_paragraph(body)
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "metric"
    table.cell(0, 1).text = "value"
    table.cell(1, 0).text = "nDCG@10"
    table.cell(1, 1).text = "0.87"
    document.save(path)
    return path


@pytest.fixture
def fixture_markdown(tmp_path: Path) -> Path:
    """Markdown with front matter, nested headings, a list and a fenced code block."""
    path = tmp_path / "lecture.md"
    path.write_text(
        "---\n"
        'title: "Hybrid Retrieval"\n'
        "language: en\n"
        "---\n"
        "\n"
        "# Hybrid Retrieval\n"
        "\n"
        "Dense and lexical retrieval fail in complementary ways.\n"
        "\n"
        "## Reciprocal Rank Fusion\n"
        "\n"
        "RRF sums one over k plus rank, with k conventionally 60.\n"
        "\n"
        "- Robust to incomparable score scales.\n"
        "- Needs only ranks, never raw scores.\n"
        "\n"
        "```python\n"
        "# not a heading\n"
        "score = 1 / (60 + rank)\n"
        "```\n"
        "\n"
        "## التطبيع العربي\n"
        "\n"
        "يجب أن يمر الاستعلام والوثيقة بخط التطبيع نفسه.\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def fixture_plain_text(tmp_path: Path) -> Path:
    """Plain text with no headings at all, to exercise the fallback sectioniser."""
    path = tmp_path / "raw.txt"
    paragraphs = [f"Paragraph number {index} about optimisation." for index in range(1, 16)]
    path.write_text("\n\n".join(paragraphs), encoding="utf-8")
    return path


@pytest.fixture(scope="session")
def mini_corpus(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small bilingual corpus with known, distinguishable content.

    Each document owns a distinctive term so a test can assert *which* document a
    query should retrieve, in either language.
    """
    root = tmp_path_factory.mktemp("mini_corpus")
    documents = {
        "attention.md": (
            "# Scaled Dot-Product Attention\n\n"
            "Attention computes the softmax of Q times K transpose divided by the square "
            "root of d_k, and multiplies the result by V. Without that division the dot "
            "products grow with dimension and the softmax saturates.\n\n"
            "## Multi-head attention\n\n"
            "The base transformer uses eight heads with d_model of 512, giving 64 "
            "dimensions per head. Different heads learn different relations.\n"
        ),
        "optimisation.md": (
            "# Gradient Descent\n\n"
            "Gradient descent updates parameters against the gradient. The learning rate "
            "alpha is the most important hyperparameter.\n\n"
            "## Adam\n\n"
            "Adam keeps a first-moment estimate with decay beta-1 of 0.9 and a "
            "second-moment estimate with decay beta-2 of 0.999, and divides the step by "
            "the square root of the second moment plus epsilon, which is 1e-8.\n"
        ),
        "arabic_attention.md": (
            "# الانتباه الذاتي\n\n"
            "يحسب الانتباه بالجداء القياسي المقيس دالة سوفت-ماكس لحاصل ضرب مصفوفة "
            "الاستعلامات في منقول مصفوفة المفاتيح مقسوما على الجذر التربيعي لبعد المفتاح.\n\n"
            "## الرؤوس المتعددة\n\n"
            "يستعمل النموذج الأساس ثمانية رؤوس مع بعد نموذج قدره 512 أي 64 بعدا لكل رأس.\n"
        ),
        "arabic_clustering.md": (
            "# التجميع\n\n"
            "تقسم خوارزمية المتوسطات-ك البيانات إلى ك عنقودا بتكرار خطوتي الإسناد وتحديث "
            "المراكز، وهي مضمونة التقارب إلى نهاية صغرى محلية.\n\n"
            "## معامل الظل\n\n"
            "يقيس معامل الظل جودة التجميع وتقع قيمته بين سالب واحد وواحد.\n"
        ),
    }
    for name, body in documents.items():
        (root / name).write_text(body, encoding="utf-8")
    return root


@pytest.fixture(scope="session")
def indexed(tmp_path_factory: pytest.TempPathFactory, mini_corpus: Path) -> Settings:
    """Settings pointing at a fully built index over ``mini_corpus``.

    Built once per session with the deterministic hashing embedder, so no test ever
    downloads a model and every test sees the same ranking.
    """
    from mishkat.index.builder import IndexBuilder

    data_dir = tmp_path_factory.mktemp("indexed")
    cfg = Settings(
        _env_file=None,
        data_dir=data_dir / "data",
        models_dir=data_dir / "models",
        corpus_dir=mini_corpus,
        embedding_model="hash-test",
        rerank_enabled=False,
        llm_provider="echo-test",
        chunk_target_tokens=128,
        chunk_min_tokens=16,
    )
    cfg.ensure_dirs()
    IndexBuilder(cfg).build(mini_corpus)
    return cfg
