# DECISIONS.md

An append-only log of every judgement call made autonomously while building Mishkat,
with the alternatives that were rejected and why. Formal, long-lived architectural
decisions also get a numbered ADR in [`docs/adr/`](docs/adr/); this file is the
running narrative, including the small calls that never warrant an ADR.

Format: `### D-NNN — <decision>` · **Phase** · **Chose** / **Rejected** / **Why**.

---

### D-001 — Build on `main` in the user's checkout rather than an isolated worktree
**Phase:** P0
**Chose:** Commit directly to `main` in `/Users/nourhant/Dev/mishkat`.
**Rejected:** A `.claude/worktrees/` branch.
**Why:** The repository was empty (no commits) and created specifically for this build,
so there was nothing to protect from clobbering, and a worktree would have left the
deliverable outside the directory the user will actually open. The task also asks for a
`v1.0.0` tag and push commands, both of which target `main`.

### D-002 — Python 3.12, not 3.13/3.14
**Phase:** P0
**Chose:** Pin `requires-python = ">=3.12,<3.13"`; `uv` installs CPython 3.12.14.
**Rejected:** The system's Python 3.14.
**Why:** The ML stack (`torch`, `sentence-transformers`, `faster-whisper`, `lancedb`)
has the widest, best-tested wheel coverage on 3.12 for `arm64` macOS. Newer runtimes
would have meant source builds and a fragile setup, which contradicts the "≤ 3 commands
to quickstart" goal.

### D-003 — Heavy ML dependencies live in an optional `ml` extra
**Phase:** P0
**Chose:** `torch`, `sentence-transformers`, `transformers` and `faster-whisper` are in
`[project.optional-dependencies].ml`; the base install is light.
**Rejected:** One flat dependency list.
**Why:** GitHub Actions on `ubuntu-latest` must stay fast and must never download a
2 GB checkpoint. Splitting the extras lets CI run the *entire* ingestion → chunking →
BM25 → RRF → citation pipeline with a deterministic embedder, while the developer
machine gets the real models via `uv sync --all-extras`.

### D-004 — A deterministic `hash-test` embedder instead of mocking retrieval in tests
**Phase:** P0
**Chose:** `MISHKAT_EMBEDDING_MODEL=hash-test` selects a real, deterministic hashing
embedder (character n-gram → fixed-dimension vector) implementing the same interface.
**Rejected:** `unittest.mock` on the retriever; skipping retrieval tests in CI.
**Why:** Mocking the retriever would mean CI never executes the code that actually
breaks — fusion, ranking, citation mapping. A degenerate-but-real embedder keeps every
line of the pipeline under test and keeps the eval harness runnable on a machine with
no models, which is what makes the CI nDCG regression gate possible at all.

### D-005 — `structlog` with a bounded in-memory trace registry
**Phase:** P0
**Chose:** An LRU of the last 256 traces in-process, exposed at `/api/debug/trace/{id}`.
**Rejected:** OpenTelemetry + a collector; writing traces to disk.
**Why:** The product is explicitly local-first and single-user. OTel would add a daemon
and a network dependency to a tool whose selling point is that it needs neither. A
bounded ring buffer gives the same debugging payoff — per-stage timings for the request
you just made — at zero operational cost, and the memory ceiling is fixed.

### D-006 — Mechanical enforcement of the "no stubs" rule
**Phase:** P0
**Chose:** `scripts/check_no_stubs.py` — an AST pass that rejects `TODO`/`FIXME` markers,
placeholder function bodies, and commented-out code — wired into pre-commit and CI.
**Rejected:** Trusting review; a `grep` for "TODO".
**Why:** "Every feature listed is a feature that runs" is only a real guarantee if a
machine checks it. `grep` cannot tell a stub body from a real one; the AST pass can, and
it correctly exempts `@abstractmethod` and `Protocol` members, which legitimately have
empty bodies.
