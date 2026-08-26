"""Prompt construction for grounded, cited, language-pinned answers.

Three things this prompt has to get right, in order of how badly they fail otherwise:

1. **Language pinning.** A 7B multilingual model asked an Arabic question under an
   English system prompt will sometimes answer in English — and, observed on
   qwen2.5:7b during development, sometimes in Chinese. The system prompt is therefore
   written *in the question's language* and states the required output language
   explicitly. Nothing else fixes this reliably at this model size.
2. **Citation discipline.** Passages are numbered, each with its real source and
   locator, and the instruction demands a ``[n]`` marker after every claim. Numbers,
   not titles, because a small model will happily invent a plausible title.
3. **Refusal.** The exact refusal sentence is supplied verbatim, so refusal detection
   is a string comparison rather than a sentiment guess.
"""

from __future__ import annotations

from mishkat.arabic import arabic_ratio
from mishkat.llm.base import Message
from mishkat.schemas import Language, RetrievedChunk
from mishkat.tokenization import estimate_tokens, truncate_to_tokens

REFUSAL_EN = (
    "The provided course material does not contain enough information to answer this question."
)
REFUSAL_AR = "لا تحتوي المواد الدراسية المتاحة على معلومات كافية للإجابة عن هذا السؤال."

SYSTEM_EN = f"""You are Mishkat, a study assistant that answers strictly from the course material supplied to you.

RULES — follow all of them:
1. Answer ONLY from the numbered passages below. Never use outside knowledge, and never guess.
2. Put a citation marker like [1] immediately after every sentence that makes a factual claim. Cite the passage the claim came from. If a sentence draws on two passages, write [1][3].
3. If the passages do not contain enough to answer, reply with exactly this sentence and nothing else: "{REFUSAL_EN}"
4. Do not mention passage numbers in prose ("passage 2 says..."). Use only the bracket markers.
5. Answer in ENGLISH. Be concise: 2-5 sentences unless the question asks for a list.
6. Write in the Latin alphabet only. Never emit Chinese, Japanese, Korean, Cyrillic or Devanagari characters.

FORMAT EXAMPLE — copy this shape exactly, markers included:
Question: How large is the learning rate in Adam by default?
Answer: Adam's default learning rate is 0.001. [2] It also applies a bias correction to both moment estimates. [2][4]
"""

SYSTEM_AR = f"""أنت «مشكاة»، مساعد دراسي يجيب حصريًا من المواد الدراسية المزوَّدة إليك.

القواعد — التزم بها جميعًا:
1. أجب فقط من المقاطع المرقَّمة أدناه. لا تستعمل أي معرفة خارجية، ولا تخمّن أبدًا.
2. ضع علامة إسناد مثل [1] بعد كل جملة تتضمن ادّعاءً واقعيًّا، مشيرًا إلى المقطع الذي جاء منه. وإن اعتمدت الجملة على مقطعين فاكتب [1][3].
3. إذا لم تكن المقاطع كافية للإجابة، فاكتب هذه الجملة بالضبط ولا شيء غيرها: "{REFUSAL_AR}"
4. لا تذكر أرقام المقاطع داخل النص («يقول المقطع الثاني...»)، بل استعمل علامات الأقواس فقط.
5. أجب باللغة العربية حصريًا. كن موجزًا: من جملتين إلى خمس جمل، إلا إذا طلب السؤال قائمة.
6. اكتب بالحرف العربي وحده، ويجوز إبقاء المصطلحات التقنية بالحرف اللاتيني. لا تستعمل أبدًا الحروف الصينية أو اليابانية أو الكورية أو السيريلية أو الديوناغرية.

مثال على الصياغة المطلوبة — التزم بهذا الشكل بالضبط، بما فيه علامات الإسناد:
السؤال: كم يبلغ معدل التعلّم الافتراضي في خوارزمية آدم؟
الإجابة: معدل التعلّم الافتراضي في آدم هو 0.001. [2] وتطبّق الخوارزمية كذلك تصحيحًا للانحياز على تقديري العزم. [2][4]
"""

_USER_EN = """CONTEXT PASSAGES
{passages}

QUESTION: {question}"""

_USER_AR = """المقاطع المرجعية
{passages}

السؤال: {question}"""

#: Leave room for the system prompt, the question and the answer itself.
DEFAULT_CONTEXT_TOKEN_BUDGET = 3000

#: Appended on the one retry allowed when an answer comes back with foreign script in
#: it. Repeating the constraint as a user-turn instruction is markedly more effective on
#: a 7B model than restating it in the system prompt.
RETRY_SCRIPT_EN = (
    "\n\nIMPORTANT: your previous attempt contained characters from another writing "
    "system. Rewrite the answer using only the Latin alphabet, keeping the same "
    "citation markers."
)
RETRY_SCRIPT_AR = (
    "\n\nتنبيه مهم: احتوت محاولتك السابقة على حروف من نظام كتابة آخر. أعد كتابة "
    "الإجابة بالحرف العربي وحده مع الإبقاء على علامات الإسناد نفسها."
)


def retry_script_instruction(language: Language) -> str:
    """The corrective instruction for the single script-contamination retry."""
    return RETRY_SCRIPT_AR if language is Language.ARABIC else RETRY_SCRIPT_EN


#: No single passage may swallow the whole budget.
MAX_TOKENS_PER_PASSAGE = 700


def detect_question_language(question: str) -> Language:
    """Which language the answer must be written in.

    The rule is deliberately asymmetric: **any** Arabic word means answer in Arabic.
    A ratio threshold gets this wrong on the most common real question shape, where an
    Arabic sentence carries an untranslated technical term — "ما هو self-attention؟" is
    only 24% Arabic *letters* and is unmistakably an Arabic question. The reverse
    mistake, an English question carrying an Arabic word, essentially does not happen.
    """
    if any(len(word) >= 2 and arabic_ratio(word) > 0.5 for word in question.split()):
        return Language.ARABIC
    if arabic_ratio(question) >= 0.4:
        return Language.ARABIC
    return Language.ENGLISH


def refusal_text(language: Language) -> str:
    """The exact refusal sentence for a language."""
    return REFUSAL_AR if language is Language.ARABIC else REFUSAL_EN


def format_passage(index: int, hit: RetrievedChunk, *, language: Language) -> str:
    """One numbered passage, headed by its real source and locator."""
    chunk = hit.chunk
    locator = chunk.locator.label_ar if language is Language.ARABIC else chunk.locator.label
    heading = chunk.heading_trail
    header = f"{chunk.title} — {locator}"
    if heading and heading != chunk.title:
        header = f"{header} — {heading}"
    body = truncate_to_tokens(chunk.text, MAX_TOKENS_PER_PASSAGE)
    return f"[{index}] {header}\n{body}"


def select_passages(
    hits: list[RetrievedChunk], *, language: Language, token_budget: int
) -> list[RetrievedChunk]:
    """Take hits in rank order until the context budget is spent.

    Truncating the *list* rather than the passages keeps every passage that survives
    intact, which matters because a citation must resolve to a real span — a passage
    cut in half can strand the sentence the answer relies on.
    """
    selected: list[RetrievedChunk] = []
    used = 0
    for hit in hits:
        cost = estimate_tokens(format_passage(len(selected) + 1, hit, language=language))
        if selected and used + cost > token_budget:
            break
        selected.append(hit)
        used += cost
    return selected


def build_messages(
    question: str,
    hits: list[RetrievedChunk],
    *,
    language: Language | None = None,
    token_budget: int = DEFAULT_CONTEXT_TOKEN_BUDGET,
) -> tuple[list[Message], list[RetrievedChunk]]:
    """Build the chat messages and return the passages actually included.

    The second element matters: citation markers refer to *these* passages by position,
    so the caller must map ``[n]`` against exactly this list and no other.
    """
    answer_language = language or detect_question_language(question)
    selected = select_passages(hits, language=answer_language, token_budget=token_budget)
    passages = "\n\n".join(
        format_passage(index, hit, language=answer_language)
        for index, hit in enumerate(selected, start=1)
    )
    if not passages:
        passages = "(none)" if answer_language is Language.ENGLISH else "(لا يوجد)"

    if answer_language is Language.ARABIC:
        system, template = SYSTEM_AR, _USER_AR
    else:
        system, template = SYSTEM_EN, _USER_EN

    return [
        Message(role="system", content=system),
        Message(role="user", content=template.format(passages=passages, question=question.strip())),
    ], selected
