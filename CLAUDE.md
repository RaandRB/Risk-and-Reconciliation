# RandR: how to work in this repo

Synthetic multi-asset market, full-revaluation risk and NAV reconciliation. Spec: `SPEC.md`. Plan: `README.md`.
Decisions: `docs/decisions.yaml` (rendered live on the dashboard's Decisions tab by `scripts/dashboard.py`).

## Tests: new things get new tests, run only those

- Every new model behaviour gets a focused truth test in `tests/test_<module>.py` (known input, known answer:
  reprice the quotes, recover the parameters, a hand-checked VaR). Write the test with the code, not after.
- While working, run only the tests for what you touched: `uv run pytest tests/test_<module>.py`. Do not rerun the full
  suite after every change. Run the full suite once before a commit or a PR.
- A known bug you are not fixing now gets `@pytest.mark.xfail(strict=True, reason=...)`, not a deleted assertion. The reason
  cites the V2 id or brief that will fix it.
- Tests go with their code: deleting or replacing code deletes or replaces its tests.
- `tests/test_imports.py` holds the package order; a new package gets its place there (in the design step), not a skip.
- `tests/test_docs_consistency.py` runs in well under a second; run it after any edit to README, SPEC, decisions files or a page script.

## Where code lives

- Models live in `src/randr/`, one package per object (decision A1): `curves/`, `surfaces/`, `scenarios/`, `risk/`, later
  `conventions/`, `forwards/`, `market/`, `pricing/`, `explain/`. Imports go one way: conventions -> curves -> forwards/surfaces -> market -> pricing.
- `scripts/build_*.py` only read data, call `src/randr`, and write pages. No model code in scripts.
- One-off studies go in `experiments/` (see its README). No versioned file names in `reports/`.

## Decisions: one source

- `docs/decisions.yaml` is the only place a decision is made. SPEC and README refer to cards by id ("decided M1").
  A card id is its group's `prefix` plus a number (C2: curves); SPEC sections are written with a section sign (§B8), so a
  bare letter-and-number always means a card. The dashboard shows the legend from the yaml.
  A card goes `draft` (a question) -> `open` (options, recommendation, challenge) -> `decided`.
- When a card is decided: set `status`, `choice` (with date), add `supersedes:` with the exact phrases it makes wrong, and
  `touches:` with the SPEC sections it changes, then fix those places. `tests/test_docs_consistency.py` fails until they agree.
- `docs/decisions.md` holds only what has not moved to the board yet; where they disagree, the board wins.
- V2 has one list: README's `## V2`, each item with a stable id (`V2.7`). Anything deferred is added there with the next
  id; SPEC, cards, notes and pages cite the id and never keep their own list. The curves page renders the list from the README.

## Page builds are slow: never recompute for text

- `scripts/build_curves_surfaces.py` computes figures once (about 4 to 8 minutes) and caches them in
  `data/_cache/curves_figures.pkl`, keyed on the model code (`src/randr/**`), the script above its `# ---- content` marker, and the data.
- Wording, layout and explainer edits go below the marker and reuse the cache: never pass `--recompute` for text.
- Changing anything in `src/randr` invalidates the cache, so batch model changes and recompute once.

## Checking a figure or page

- Name the exact file you checked, with its mtime and md5 (`ls -l --time-style=full-iso f && md5sum f`), and check the
  mtime is after the build you ran. Two files with the same md5 are one figure: delete the copy.

## How work flows

The user works from the dashboard, `uv run python scripts/board.py` at http://localhost:8765/, with the terminal beside it.
It shows what waits on the user, progress (the README checklists), briefs and audits, and has buttons that open a Claude
session in a new Windows Terminal tab for each step (the prompts are in `scripts/board.py`). It serves `reports/`,
renders any `.md` at `/doc/<path>`, and reloads pages when their files change. The decisions board's Send button writes
the user's marks to `data/_board/inbox.md`.

The user reads HTML, not markdown in a terminal. Anything they should read (a brief, an audit, a research note, an
explanation longer than a few lines) goes into a file: `docs/designs/`, `docs/briefs/`, `docs/builds/`, `docs/audits/`
(one file name per piece of work across all four), or `docs/notes/YYYY-MM-DD-<topic>.md`.
Reply with its link, `http://localhost:8765/doc/<path>`, and a few lines. Markdown with `$...$` TeX renders there.

The usual loop. The commands in `.claude/skills/` say what each step must produce, not how:

1. `/scope <area>`: draft questions on the board. The user keeps, drops, rewords and adds, then Send.
2. `/record`: apply what came back.
3. `/research <ids>`: options, evidence and a recommendation, plus an independent challenge from the `challenger` agent.
   The user chooses on the board, Send, `/record`.
4. `/design <ids>`: the software plan in `docs/designs/`: where code goes, what is reused, what is deleted. Reviewed by
   the `reviewer` agent.
5. `/brief <design>`: the page the user reads and approves (Approve button) in `docs/briefs/`, same file name.
6. `/build <brief>`: in a fresh session on the stage's branch; build note in `docs/builds/`.
7. `/audit <brief>`: the `auditor` agent checks the build against brief and design, once. The user picks the findings
   to fix; `/build` again (Fix) fixes only those.
8. `/spec <brief>`: SPEC and README describe what was built; closes the work on the dashboard.

What must hold, however the steps change:

- The user decides. Sessions propose, explain, recommend and argue; a card becomes decided only by recording the user's choice.
- No one signs off on their own work. Recommendations get a challenge from a context that did not write them; builds
  get an audit from a context that did not build them; tests are the neutral check in between.
- The state lives in files (the yaml, briefs, tests, pages), not in a conversation, so any step can start in a fresh
  session. Start one when the context is long (the third compaction at the latest).
- If a step can be done better, propose it to the user. Change these rules only with their agreement.

## Git

- Branch per stage off `main`; PR per card. Commit only when asked.
- No AI co-author or "Generated with" lines in commits or PRs.
