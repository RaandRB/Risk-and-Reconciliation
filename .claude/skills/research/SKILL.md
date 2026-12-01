---
name: research
description: "Turn kept draft questions into open decision cards: options, evidence from this data, a recommendation, and an independent challenge."
argument-hint: "card ids, or 'all kept'"
disable-model-invocation: true
---

Goal: for each card in $ARGUMENTS, enough for the user to understand the choice and make it. You recommend; you do not decide.

- Fill options (key, label, what, leads_to), rec, rec_why, stakes, context and figs; set `status: open`. Include the options a careful practitioner would consider, including ones you would not recommend.
- Evidence from this repo where it changes the answer: numbers from the cached figures as `{{tokens}}`, or a dated script in `experiments/`. Never `--recompute` a page for this.
- Write for someone learning the topic: what the question is, the idea, the math where it helps, the evidence, the choice.
- Then give each card to the `challenger` agent (a fresh context that did not see your reasoning). Put its points in the card's `challenge:` list, keeping their substance even if you disagree. If it changes your mind, change the rec and say why in rec_why.
- No production code.

Stop when every card is open with a challenge. If the explanation outgrows a card, put the long form in docs/notes/YYYY-MM-DD-<topic>.md and link it from the card. The user chooses on the board and presses Send; then /record.
