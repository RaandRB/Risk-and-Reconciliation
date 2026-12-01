---
name: scope
description: "Propose the questions that must be decided before an area can be built, as draft cards on the decisions board."
argument-hint: "area, e.g. Stage 2 pricers"
disable-model-invocation: true
---

Goal: a short list of the questions that block building $ARGUMENTS, on the board for the user to prune. Not answers yet.

- Find what is left: the README stage checklist, open items in SPEC.md, docs/decisions.md, the decided cards (do not re-ask them), and the code that exists.
- Add each question to docs/decisions.yaml as `status: draft` with id, group, title, question, a one-line `why` (what goes wrong if it is left undecided) and `depends`. Set `board.title` and `board.lede`.
- Few questions that block building beat many that do not. In your reply, name what you think is not worth a card and the default you would use, so the user can disagree.
- The board is the Decisions tab of the dashboard (`scripts/board.py`); it renders from the yaml on each request, so there is nothing to rebuild.

Stop when the drafts are on the board. The user keeps, drops, rewords and adds questions there and presses Send; then /record.
