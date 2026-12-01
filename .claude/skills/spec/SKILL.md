---
name: spec
description: "After the audit fixes: make SPEC and README describe what was built for this brief."
argument-hint: "brief path in docs/briefs/"
disable-model-invocation: true
---

Goal: SPEC.md describes the modules this brief built as they are, so it can be read without the briefs, notes and build logs behind it.

- Rewrite the SPEC sections the brief touched from plan to as-built: the model, its inputs and outputs, where it lives, the tests that pin it, the page that explains it. Cite card ids; keep it short.
- Tick the README checklist items the build delivered. Anything deferred goes to README's V2 list with the next id.
- List docs/notes and experiments/ files this stage made obsolete; delete them only if the user agrees.
- `uv run pytest tests/test_docs_consistency.py` passes.
- Add `Spec updated: YYYY-MM-DD` under the brief's title; that closes the stage on the dashboard.

Reply with the SPEC sections you changed and a few lines.
