## What & why

<!-- One paragraph. What changes, and what problem it solves. -->

## How it was verified

<!-- Paste the real command output. "It should work" is not verification. -->

```
$ make lint typecheck test
```

## Evaluation impact

- [ ] `make eval` run and `evals/results/latest.json` compared to baseline
- [ ] nDCG@10 delta: ______ (a drop > 3% must be justified here)
- [ ] Not applicable (no change to ingestion / chunking / retrieval / prompts)

## Checklist

- [ ] Types annotated; `mypy --strict` clean
- [ ] Tests added or updated; coverage on core modules still ≥ 80%
- [ ] No `TODO`, `FIXME`, stub bodies, or commented-out code
- [ ] Arabic behaviour considered (normalization, RTL, no mojibake)
- [ ] Docs / ADR updated if a non-obvious decision was made
