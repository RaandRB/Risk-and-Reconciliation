---
name: design
description: "Plan how decided cards land in the code, before the brief: where each piece goes, what it reuses, what gets deleted. Reviewed by the reviewer agent."
argument-hint: "card ids, or empty for every decided card not in a brief"
disable-model-invocation: true
---

Goal: docs/designs/YYYY-MM-DD-<slug>.md, the software plan the brief and the build follow, so the stage adds what it needs and leaves nothing to refactor or clean up later.

- Read the cards, the SPEC sections they touch, and the code as it is now. No production code.
- Where each new piece goes (package per A1, file), its public interface, and what existing code it calls instead of rewriting.
- What existing code changes, and what becomes dead or duplicate and is deleted in the same build, with its tests.
- The tests that pin the stage: one truth test per behaviour that matters, not one per helper.
- As long as the stage needs: a small stage gets a short design. Do not build for V2 beyond not blocking the V2 ids the cards cite.
- Give it to the `reviewer` agent. Put its points in a `## Review` section, keeping their substance; change the design where they convince you.

Reply with the link http://localhost:8765/doc/docs/designs/<file> and a few lines. Next: /brief with this design.
