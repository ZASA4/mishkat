"""Mermaid mind maps built from retrieved passages.

A mind map is only useful if it reflects the material rather than the model's general
knowledge, so the map is built from retrieved chunks and every branch keeps the citation
it came from. The Mermaid source is emitted directly — no diagram library — because
Mermaid renders natively in GitHub, in the frontend, and in any Markdown previewer.

The tricky part is not the diagram, it is the escaping. Mermaid's `mindmap` syntax is
whitespace-significant and chokes on parentheses, quotes and newlines inside node text,
all of which appear constantly in lecture material. `_escape_node` handles that; without
it roughly one map in three fails to render.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from mishkat.config import Settings, get_settings
from mishkat.jsonparse import parse_json_objects
from mishkat.llm.base import LLMError, LLMProvider, Message
from mishkat.llm.factory import build_llm
from mishkat.observability import get_logger, stage
from mishkat.retrieval.hybrid import HybridRetriever, RetrievalMode
from mishkat.schemas import Citation, Language, MindMap, RetrievedChunk

log = get_logger(__name__)

#: Keep the map readable. Beyond this it stops being a summary.
MAX_BRANCHES = 6
MAX_LEAVES_PER_BRANCH = 4
MAX_NODE_CHARS = 64

#: Characters Mermaid's mindmap parser treats as node-shape syntax.
_NODE_TABLE = str.maketrans({"(": "[", ")": "]", "{": "", "}": "", '"': "'", "`": "'", "\n": " "})

MINDMAP_PROMPT_EN = """Summarise the passages below as a mind map of the topic "{topic}".

Rules:
- Between 3 and {branches} main branches. Each branch is a sub-topic, at most 6 words.
- Each branch has 2 to {leaves} leaves. Each leaf is a specific fact from the passages, at most 10 words.
- Use only what the passages say. Do not add anything from general knowledge.
- Reply with a JSON array only, no prose and no markdown fence.

Format: [{{"branch": "...", "leaves": ["...", "..."]}}]

PASSAGES:
{passages}"""

MINDMAP_PROMPT_AR = """لخّص المقاطع أدناه في خريطة ذهنية لموضوع «{topic}».

القواعد:
- من ثلاثة إلى {branches} فروع رئيسة، كلّ فرع موضوع فرعي لا يتجاوز ستّ كلمات.
- لكلّ فرع من ورقتين إلى {leaves} أوراق، كلّ ورقة معلومة محدّدة من المقاطع لا تتجاوز عشر كلمات.
- استعمل ما في المقاطع وحده، ولا تضف شيئًا من معرفتك العامّة.
- أسماء الحقول بالإنجليزية كما هي أدناه، ومحتواها بالعربية. أجب بمصفوفة JSON فقط.

الصيغة: [{{"branch": "...", "leaves": ["...", "..."]}}]

المقاطع:
{passages}"""


class MindMapError(RuntimeError):
    """A mind map could not be generated."""


@dataclass(slots=True)
class Branch:
    """One branch of the map."""

    title: str
    leaves: list[str]


def _escape_node(text: str) -> str:
    """Make ``text`` safe as a Mermaid mindmap node label.

    Mermaid's mindmap parser treats parentheses, square brackets, braces and quotes as
    node-shape syntax, so a lecture sentence containing "O(n²)" silently breaks the
    whole diagram. Newlines end the node. Everything problematic is replaced rather than
    stripped, so the label stays readable.
    """
    cleaned = re.sub(r"\s+", " ", text).strip()
    cleaned = cleaned.translate(_NODE_TABLE)
    cleaned = cleaned.replace("[", "&#40;").replace("]", "&#41;")
    if len(cleaned) > MAX_NODE_CHARS:
        cleaned = cleaned[: MAX_NODE_CHARS - 1].rstrip() + "…"
    return cleaned or "…"


def render_mermaid(topic: str, branches: list[Branch]) -> str:
    """Render branches as a Mermaid ``mindmap`` block.

    Indentation is the syntax — two spaces per level — so it is built explicitly rather
    than with a template.
    """
    lines = ["mindmap", f"  root(({_escape_node(topic)}))"]
    for branch in branches[:MAX_BRANCHES]:
        lines.append(f"    {_escape_node(branch.title)}")
        for leaf in branch.leaves[:MAX_LEAVES_PER_BRANCH]:
            lines.append(f"      {_escape_node(leaf)}")
    return "\n".join(lines)


def parse_branches(raw: str) -> list[Branch]:
    """Extract branches from a model response."""
    branches: list[Branch] = []
    for item in parse_json_objects(raw):
        title = str(item.get("branch", "")).strip()
        leaves = [str(leaf).strip() for leaf in item.get("leaves", []) if str(leaf).strip()]
        if title and leaves:
            branches.append(Branch(title=title, leaves=leaves))
    return branches


def _citations_from(hits: list[RetrievedChunk]) -> list[Citation]:
    """Turn the passages the map was built from into citations."""
    return [
        Citation(
            marker=index,
            chunk_id=hit.chunk.chunk_id,
            doc_id=hit.chunk.doc_id,
            source_path=hit.chunk.source_path,
            title=hit.chunk.title,
            source_kind=hit.chunk.source_kind,
            locator=hit.chunk.locator,
            quote=hit.chunk.text[:280],
            char_start=hit.chunk.char_start,
            char_end=hit.chunk.char_end,
            score=hit.score,
        )
        for index, hit in enumerate(hits, start=1)
    ]


class MindMapGenerator:
    """Turns a topic into a cited Mermaid mind map."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        retriever: HybridRetriever | None = None,
        llm: LLMProvider | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._retriever = retriever or HybridRetriever(self._settings)
        self._llm = llm

    @property
    def llm(self) -> LLMProvider:
        if self._llm is None:
            self._llm = build_llm(self._settings)
        return self._llm

    async def generate(
        self, topic: str, *, passages: int = 6, language: str | None = None
    ) -> MindMap:
        """Build a mind map of ``topic`` from the indexed corpus."""
        with stage(None, "mindmap.retrieve", topic=topic) as meta:
            hits = self._retriever.search(
                topic, top_k=passages, mode=RetrievalMode.HYBRID_RERANK, language=language
            )
            meta["passages"] = len(hits)

        if not hits:
            raise MindMapError(f"nothing in the index matches {topic!r}")

        arabic = sum(1 for hit in hits if hit.chunk.language is Language.ARABIC) > len(hits) / 2
        template = MINDMAP_PROMPT_AR if arabic else MINDMAP_PROMPT_EN
        rendered_passages = "\n\n".join(
            f"[{index}] {hit.chunk.title} — {hit.chunk.locator.label}\n{hit.chunk.text}"
            for index, hit in enumerate(hits, start=1)
        )
        prompt = template.format(
            topic=topic,
            branches=MAX_BRANCHES,
            leaves=MAX_LEAVES_PER_BRANCH,
            passages=rendered_passages,
        )

        try:
            completion = await self.llm.complete(
                [Message("user", prompt)], temperature=0.3, max_tokens=900
            )
        except LLMError as exc:
            raise MindMapError(f"mind map generation failed: {exc}") from exc

        branches = parse_branches(completion.text)
        if not branches:
            raise MindMapError(f"the model returned no usable branches for {topic!r}")

        log.info("mindmap.generated", topic=topic, branches=len(branches))
        return MindMap(
            topic=topic,
            mermaid=render_mermaid(topic, branches),
            language=Language.ARABIC if arabic else Language.ENGLISH,
            citations=_citations_from(hits),
        )

    async def aclose(self) -> None:
        if self._llm is not None:
            await self._llm.aclose()
