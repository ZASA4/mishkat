# ADR 0005 — An LLM provider abstraction, with Ollama as the working default

**Status:** accepted · **Date:** 2026-08-26 · **Phase:** P3

## Context

Mishkat's default is qwen2.5:7b-instruct-q4_K_M under Ollama, and that is the
configuration everything is prompted, tuned and evaluated against. An abstraction over
model providers is the kind of thing that is usually built for imagined future needs and
then never used — so it needs justifying, not assuming.

## Decision

Define `LLMProvider` as an ABC with four implementations, selected purely by
`MISHKAT_LLM_PROVIDER`:

| provider | why it exists |
|---|---|
| `ollama` | the default; fully offline; what every number in this repo was measured on |
| `openai` | the OpenAI-compatible API is the de-facto standard for local servers — LM Studio, vLLM, llama.cpp — so one implementation covers a bigger model on the same machine |
| `anthropic` | for a user who has a key and wants a stronger answer-quality judge in the eval harness |
| `echo-test` | a deterministic extractive stand-in so CI exercises prompting, citation resolution, refusal and SSE with no model and no network |

## Alternatives considered

**Call Ollama directly.** One fewer indirection, and it makes two real things
impossible: pointing at a 70B model on a bigger machine without editing the prompt
layer, and running the whole pipeline in CI. The second is not hypothetical — the
`echo-test` provider is what allows GitHub Actions to run the nDCG regression gate on
`ubuntu-latest` in under a minute.

**LangChain / LiteLLM.** Both solve this and bring a dependency tree far larger than the
problem. `LLMProvider` is 90 lines; each implementation is 120. In a project whose value
proposition is that the pipeline is inspectable end to end, a framework that hides the
prompt is a liability, not a convenience.

**A `Protocol` instead of an ABC.** Structural typing would work. An ABC was chosen so
that `__init__(settings)` is part of the contract, which is what lets the factory
construct any provider uniformly.

## Consequences

**Good.** Every implementation here is used by something: Ollama by the product,
`echo-test` by the whole Python suite and by CI, `openai` documented for users with better hardware,
`anthropic` for a stronger eval judge. No call site names a provider, so switching is an
environment variable.

**Bad.** Four implementations of streaming means four sets of delta-parsing quirks
(Ollama's NDJSON, OpenAI's `data:` SSE with `[DONE]`, Anthropic's typed events). Each is
tested against `httpx.MockTransport` rather than a live server, so the tests cover the
wire format but not a provider's behavioural drift.

**Consequence for honesty.** Prompts are tuned for a 7B model — the format exemplar and
the script constraint exist because qwen2.5:7b needed them. A frontier model would not,
and would probably do slightly better without them. That is stated in the README rather
than papered over.
