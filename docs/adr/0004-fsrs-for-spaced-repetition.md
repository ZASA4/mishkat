# ADR 0004 — FSRS for the review schedule

**Status:** accepted · **Date:** 2026-08-26 · **Phase:** P5

## Context

Generating flashcards is the easy half. Deciding *when* to show each card again is what
determines whether a student actually retains anything, and it is the half most tools
either skip or implement badly.

## Decision

Implement **FSRS (Free Spaced Repetition Scheduler)**, the FSRS-4.5 weight set, directly
in `study/fsrs.py`.

FSRS models memory with two variables per card — **stability** (how many days until
recall probability falls to 90%) and **difficulty** (0–10, how hard this specific item
is for this learner) — and updates both from each review's grade and the elapsed
interval.

## Alternatives considered

**SM-2, the classic Anki algorithm.** Simple and well understood, and it has two defects
that matter. It tracks only an ease factor, so it cannot distinguish "I forgot because
it is a hard card" from "I forgot because it has been three months". And it ignores how
long you *actually* waited: reviewing a card early or late produces the same next
interval, which is wrong in both directions. FSRS uses elapsed time as an input.

**A hand-rolled interval heuristic** (double on success, reset on failure). Honest and
crude. It cannot target a retention rate, so a learner has no way to trade study time
against how much they remember.

**Depend on the `fsrs` PyPI package.** The obvious choice, and rejected for two reasons.
The scheduler is roughly 120 lines of arithmetic; adding a dependency to avoid writing
them, in a project whose entire premise is that the pipeline is auditable, is the wrong
trade. And implementing it in-repo means it can be unit-tested against published
reference vectors, which is what `test_fsrs.py` does — a test that would be meaningless
against a vendored implementation.

**Depend on `anki` itself.** A very large dependency for a scheduler, and it drags in a
Rust backend and a full collection format.

## Consequences

**Good.** Intervals target an explicit retention rate (0.9 by default, configurable),
so "study less, remember less" is a dial the learner controls rather than an accident.
Every review is recorded in a `ReviewLog`, so the schedule is explainable — a student
can see why a card is due. Exported `.apkg` decks carry their scheduling state.

**Bad.** FSRS has 17 weights fitted on a large public review dataset, not on this user.
Real FSRS deployments re-optimise the weights per learner after a few hundred reviews;
Mishkat ships the published defaults and does not yet re-fit. That is a documented
limitation, not a hidden one.

**Guarded.** The implementation is tested against reference vectors from the FSRS
specification, including the initial-stability table, the difficulty update, and the
lapse path — so a refactor cannot quietly change the schedule.
