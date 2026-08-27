# Recording the 45-second demo

A click-by-click script. Read the **say** lines aloud or use them as caption text; the
timings are what makes it land in 45 seconds. Everything here is real — no mock data, no
sped-up footage, no cuts mid-answer.

## Before you hit record

```bash
make demo          # corpus, index, API and web all up
```

Then:

- [ ] Browser at `http://localhost:5173`, window **1440 × 900**, zoom 100%.
- [ ] **Light mode**, **English**. The Arabic switch is the reveal; don't spend it early.
- [ ] Hide bookmarks bar, close other tabs, silence notifications.
- [ ] Ask one throwaway question first and delete it — the very first query pays for
      model loading (~9 s) and you do not want that in the recording.
- [ ] Have this text on the clipboard:
      `Why divide by the square root of d_k in scaled dot-product attention?`
- [ ] Have this second one ready to type:
      `لماذا نقسم على الجذر التربيعي لبعد المفتاح؟`

Record with QuickTime (⌘⇧5, "Record Selected Portion") or `Kap`. Export at 1440 px wide,
then convert:

```bash
ffmpeg -i demo.mov -vf "fps=12,scale=1200:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse" \
  -loop 0 docs/demo.gif
```

Target under 8 MB so GitHub renders it inline. If it is bigger, drop to `fps=10`.

---

## The script

### 0:00 – 0:06 · The problem

**Do:** Start on the empty chat view. Don't move the mouse.

**Say:** "This is a folder of my actual course material — English slides, Arabic lecture
notes, a scanned handout, a recorded tutorial. Nothing left my laptop."

### 0:06 – 0:16 · Ask, and watch it stream

**Do:** Paste the English question. Press ⌘↵. Let the answer stream — do not cut.

**Say:** "I ask in English. It retrieves, then writes — and every sentence that makes a
claim gets a citation."

> The **Sources** disclosure appears before the first token. Point at it if you have a
> cursor highlight; that ordering is deliberate and worth noticing.

### 0:16 – 0:24 · The citation is the point

**Do:** Click the citation chip. The source panel opens on the right with the quoted
span highlighted and the real PDF page rendered beneath it.

**Say:** "The citation isn't a filename — it's the exact sentences, on the exact page.
Checking it takes one click."

> Pause here for a full second. This is the shot that sells the project.

### 0:24 – 0:32 · Arabic, properly

**Do:** Press `a` to switch language. The whole interface flips right-to-left. Type the
Arabic question and send.

**Say:** "Now Arabic. The interface flips, and it answers in Arabic — including from a
PDF that was scanned, OCR'd, and repaired from mojibake."

> If the answer is slow, cut from the moment you press send to the finished answer. That
> is the one cut allowed, and it is honest because the README states the 4.3 tok/s.

### 0:32 – 0:40 · It refuses

**Do:** Ask something the corpus cannot answer:
`What is the exam date for this course?`

**Say:** "And when the material doesn't support an answer, it says so instead of making
one up. That's measured — ten out of ten on the unanswerable set."

### 0:40 – 0:45 · The receipts

**Do:** Press `m` for Metrics. Let the page sit.

**Say:** "Every number here comes from an evaluation harness in the repo. Hybrid
retrieval plus a reranker: Recall@1 of 0.99. Citation precision 0.69 — the weakest one,
and it's on the page."

---

## What to leave out

- Flashcards and quizzes. They are good, they are not the story, and they cost ten
  seconds each to generate on camera.
- The terminal. If the demo needs a terminal to be impressive, the UI has failed.
- Dark mode. Nice, but it is not a differentiator and the shot budget is tight.

## Do not

- Do not speed up the generation. The honest number is in the README; a demo that
  implies otherwise undoes the credibility the eval bought.
- Do not stage a citation that resolves badly. If a chip opens the wrong span, that is a
  real citation-precision miss — reshoot with a different question rather than editing
  around it.
