---
name: audit
description: "Independent check of a build against its brief, design and cards by the auditor agent; reports, does not fix."
argument-hint: "brief path, and a git range (default main...HEAD)"
disable-model-invocation: true
---

Goal: a check of the build by a context that did not write it.

- Give the `auditor` agent the brief, its design (docs/designs/, same file name), the build note (docs/builds/), the card ids and the git range ($ARGUMENTS, default `main...HEAD`).
- Save its report unedited to docs/audits/<same file name as the brief>, then add a short section below it: which findings you would fix and why, and which are not worth it. The user reads it at http://localhost:8765/doc/docs/audits/<file>; reply with the link and the count of findings by severity.
- One audit per build, plus the checkpoint audit if the brief names one. A checkpoint audit (the build note still has `Next session:`) starts the file with `Checkpoint: session k` and covers what is built so far; the final audit is added under `## Final audit` and covers only what came after. After fixes, a second audit only if the user asks, and only of the fix diff.
- Fix nothing in this session; fixes are build work (the dashboard's Fix button).
