# LinkedIn drafts

Three angles on the same project. Every number below is real and comes from
`evals/results/baseline.json` and `docs/benchmarks/ablation.json` in the repository —
if you edit a figure here, re-check it against those files.

**Attach to any of them:** `docs/benchmarks/ablation.png` (the chart) or
`docs/screenshots/01-chat-citation.png` (the citation opening its source). The chart
performs better as a single image; the screenshot performs better as slide 1 of a
carousel.

---

## Draft 1 — Short hook

> I got tired of asking a chatbot about my lecture notes and having no way to tell
> whether the answer came from my lecture or from the model's imagination.
>
> So I built Mishkat — a study copilot that runs entirely on my laptop and answers only
> from my own course material, with a citation on every claim that opens the exact page,
> slide, or second of audio it came from.
>
> It's bilingual Arabic/English, and Arabic is not an afterthought: it normalises
> orthography before indexing, repairs Arabic PDFs whose text layer is mojibake, and OCRs
> scanned Arabic pages into text you can cite down to the sentence.
>
> The part I'm proudest of isn't the retrieval. It's that I can tell you how well it
> works, because I built the evaluation harness first:
>
> → Hybrid retrieval + a cross-encoder: Recall@1 0.992, nDCG@10 0.996 over 119 verified
>   questions
> → +14.3 points of Recall@1 over dense retrieval alone
> → Arabic scores at or above English on every configuration
> → Refuses 10 out of 10 questions the material can't answer, with zero false refusals
>
> And the number I'm least proud of, which is on the front page of the README: citation
> precision is 0.688. One citation in three points at a plausible neighbouring passage.
> The answer is usually right; the pointer isn't. That's a 7B-model limitation, it's
> measured, and it's the first thing on the roadmap.
>
> No API keys. No uploads. 100% offline.
>
> #MachineLearning #RAG #NLP #ArabicNLP #LocalFirst #OpenSource

**Suggested carousel (5 slides)**
1. The citation chip open beside its source page — "Every claim, one click from proof."
2. The ablation chart — "Dense 0.849 → Hybrid+rerank 0.992 Recall@1."
3. The scanned Arabic PDF, before and after — "Mojibake in. Citable Arabic out."
4. The refusal — "It says 'I don't know'. 10/10 on the unanswerable set."
5. The weak number — "Citation precision: 0.688. On the front page, not buried."

---

## Draft 2 — Technical deep-dive

> **What I learned building a bilingual RAG system that has to prove its own numbers.**
>
> I spent the last stretch building Mishkat, a local-first Arabic/English study copilot.
> Five things surprised me enough to be worth writing down.
>
> **1. BM25 beat dense retrieval — and that told me my benchmark was flawed.**
> Over 119 questions: BM25 alone hit 0.908 Recall@1, dense BGE-M3 hit 0.849. That's not
> what you'd predict for a bilingual corpus. The cause was my own dataset: questions were
> verified by requiring the gold chunk to be the best *lexical* match for the answer,
> which quietly tilts the set toward questions BM25 can find. The verification is what
> makes the ground truth trustworthy, and it biases the result. Both facts are in the
> README. A benchmark you can't argue with is one that's hiding something.
>
> **2. Fusing ranks beats fusing scores.** A BM25 score is unbounded and
> corpus-dependent. A cosine similarity is bounded and model-dependent. Any normalisation
> between them encodes an assumption the next corpus invalidates. Reciprocal Rank Fusion
> throws the scores away and keeps positions — nothing to calibrate, correct on any
> corpus. Hybrid + reranker: +14.3 points of Recall@1 over dense alone, for 965 ms
> instead of 31 ms.
>
> **3. Prompting a 7B model in English to answer in Arabic doesn't work.** With one
> English system prompt, qwen2.5:7b answered an Arabic question *in Chinese*, and
> separately wrote perfect Arabic with no citation markers at all. Two full prompts —
> each written in its own language, each ending with a worked citation example — fixed
> both. Some things you can only find by running the thing in the language you claim to
> support.
>
> **4. "Peak memory: 188 MB" was wrong, not impressive.** That's what my harness reported
> for a process holding two transformer models. On Apple Silicon the weights live in
> unified memory and never enter process RSS. The real figure is 4,984 MB. A resource
> number nobody can act on is worse than no number.
>
> **5. Refusal is a feature you have to measure or you don't have it.** Mishkat declines
> when the material can't support an answer — 10/10 on a deliberately unanswerable set,
> zero false refusals. A system evaluated only on questions it can answer looks excellent
> and hallucinates in production.
>
> Stack: Python 3.12, FastAPI, LanceDB, BGE-M3 + bge-reranker-v2-m3 on Metal, bm25s,
> Ollama, faster-whisper, Tesseract, React 18 + TypeScript. mypy strict, 591 tests, and
> a CI gate that fails the build if nDCG@10 drops more than 3%.
>
> #RAG #MachineLearning #InformationRetrieval #ArabicNLP #Python #MLOps
>
> Repo in the comments.

**Suggested carousel (6 slides)**
1. Architecture diagram — ingest → hybrid retrieval → grounded answer.
2. The ablation table, all four arms with latency.
3. The two prompts side by side — "Ask in Arabic, prompt in Arabic."
4. Before/after of the memory measurement — "188 MB → 4,984 MB."
5. The refusal, on screen.
6. The CI gate failing on a simulated regression.

---

## Draft 3 — Student story

> Last semester I had a folder that looked like this: lecture slides in English, my own
> notes in Arabic, a handout someone had photographed rather than scanned, and a
> recording of the tutorial I missed.
>
> Finding anything meant Cmd-F, one file at a time. Asking ChatGPT meant getting a
> confident paragraph I couldn't check.
>
> So I built the thing I wanted: Mishkat. You point it at that folder. You ask a question
> in Arabic or English. It answers — and every claim has a chip you click to open the
> exact page, slide, or moment in the recording it came from.
>
> Three things I insisted on:
>
> **It runs on my laptop.** No uploads, no API key, no account. My notes are my notes.
>
> **Arabic actually works.** Not "supports Arabic" in a feature list — the scanned Arabic
> handout gets OCR'd into text you can cite by sentence, the interface flips right to
> left, and it answers in the language you asked in. Arabic scores at or above English on
> every retrieval configuration I tested.
>
> **It admits when it doesn't know.** If the material can't answer your question, it says
> so. I measured this: 10 out of 10 on questions I wrote specifically to be unanswerable,
> and it never wrongly refused one it could answer.
>
> It also turns what you've read into flashcards you can export straight into Anki, and
> schedules your reviews with FSRS so you revise the thing you're about to forget rather
> than the thing you already know.
>
> Honest bit: one citation in three points at a neighbouring passage rather than the
> exact one. I know because I measured it, it's on the front page of the README, and it's
> the next thing I'm fixing.
>
> Free and open source. If you're a student drowning in mixed-language material, it's
> yours.
>
> #StudentLife #OpenSource #ArabicNLP #StudyTools #MachineLearning

**Suggested carousel (5 slides)**
1. The messy folder — slides, notes, a photographed handout, an audio file.
2. Asking in Arabic, answer in Arabic, RTL interface.
3. The citation chip open on the scanned Arabic page.
4. A flashcard, and the same card inside Anki.
5. "It says I don't know. 10/10." — the refusal on screen.

---

## Posting notes

- **Lead with the weak number in the comments, not the post**, on drafts 1 and 3. It
  reads as confidence in the thread and as hedging in the post.
- **Repo link goes in the first comment**, not the body — LinkedIn suppresses reach on
  posts with outbound links.
- Draft 2 is the one to post if the audience is ML engineers; draft 3 if it's students
  and educators; draft 1 if you're unsure.
- Every figure quoted here is regenerable with `make eval && make eval-ablation`. If you
  re-run them, re-read this file before posting.
