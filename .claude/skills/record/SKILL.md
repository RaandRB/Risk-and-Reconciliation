---
name: record
description: "Apply what the user marked on the decisions board (data/_board/inbox.md, or pasted export text) to the repo."
---

Goal: the repo says what the user decided, everywhere, and nothing more.

- Read data/_board/inbox.md (or the text the user pasted). Say its timestamp and summarise what you read before changing anything.
- Drafts: DROP deletes the card; KEEP adds `kept: YYYY-MM-DD` and leaves it a draft for /research (the dashboard offers to research kept drafts). Rewordings in notes and "Questions to add" become draft edits or new drafts.
- Choices: `status: decided`, `choice: "key, short label (date)"`, `supersedes` (exact phrases the choice makes wrong anywhere), `touches` (SPEC sections that must cite it). Fix those places; SPEC cites the card id.
- A note that is a doubt or a question is not a decision: answer it in the card's context and leave the card open.
- Unmarked cards stay as they are.
- Run `uv run pytest tests/test_docs_consistency.py` until it passes. The dashboard renders the board from the yaml, so there is nothing to rebuild.

When everything is applied, delete data/_board/inbox.md (history.md keeps a copy); that clears the "waiting to be recorded" item on the dashboard.
Finish with a few lines: what was decided, what is still open, what you changed.
