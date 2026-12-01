---
name: brief
description: "Write the build brief from a design: the page the user reads and approves, the contract the build follows and the audit checks."
argument-hint: "a design in docs/designs/, or card ids for a change small enough to need no design"
disable-model-invocation: true
---

Goal: docs/briefs/<same file name as the design>.md, a page that the user can read to understand and approve the stage, and that a session with no memory of this conversation can build from and an auditor can check.

- What the stage delivers and why, in plain words, with the card ids.
- Per card: the decision, the idea behind it (question, idea, math where it helps, evidence, choice), and what it must do as checkable statements (known input -> known answer, tolerances).
- How it fits: the design in short (where things go, what is reused, what is deleted), linking the design file. A ```mermaid diagram if it helps.
- What it deliberately does not do (cite V2 ids), order of work, what was left to the builder, known risks.
- Work too large for one build session: the order of work names the sessions (which parts each covers, and why it breaks there) and at most one checkpoint audit, after the parts everything else rests on.
- Outcomes, not steps: the builder chooses how.

Markdown with a `# Title`, rendered at http://localhost:8765/doc/docs/briefs/<file>. The user approves it with the dashboard's Approve button (which adds an `Approved:` line) or asks for edits. Do not approve it yourself. Reply with the link and a few lines.
