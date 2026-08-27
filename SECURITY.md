# Security policy

## Threat model

Mishkat runs entirely on your own machine and, by default, talks to nothing but a local
Ollama server. That removes most of the attack surface a hosted tool would have, and
leaves a specific set that this project does take seriously:

- **Path traversal.** `/api/source` serves the file behind a citation. A client-supplied
  path is resolved (collapsing `..` and following symlinks) and must land inside
  `corpus_dir` or `upload_dir`, and its extension must be on an allow-list of the formats
  Mishkat ingests. Both layers are tested, including a symlink escape.
- **Untrusted documents.** Ingested files are parsed by PyMuPDF, python-pptx, python-docx
  and Tesseract. A malicious document is a real vector against those libraries; they are
  pinned and updated, and Mishkat never executes anything a document contains.
- **Resource exhaustion.** Request bodies are capped before they are read into memory,
  question length is bounded, and the trace registry is a fixed-size ring buffer.
- **Secrets.** `.env` is gitignored and only `.env.example` is committed. `pre-commit`
  runs `detect-private-key` on every commit. Mishkat needs no API key to work.

## Out of scope

- Mishkat binds to `127.0.0.1` by default and has **no authentication**. It is a
  single-user local tool. Exposing it on a network without putting an authenticating
  reverse proxy in front of it is not a supported configuration, and reports of
  "anyone on my LAN can query my documents" will be answered with this paragraph.
- The quality of a language model's output is not a security boundary. Mishkat's defence
  against fabrication is grounding, citation and refusal, all of which are measured — but
  a model can still be wrong, and an answer is a starting point for checking a source,
  not a substitute for it.

## Reporting a vulnerability

Please do **not** open a public issue.

Report privately through GitHub's [security advisory][advisory] form on this repository,
or by private message to a maintainer. Include the version or commit, the platform, and
the smallest reproduction you can manage.

You can expect an acknowledgement within a week and an assessment within two. If the
report is valid, you will be credited in the release notes unless you prefer otherwise.

[advisory]: https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability

## Supported versions

The latest tagged release is supported. Mishkat is a single-developer project; older
versions do not receive backported fixes.
