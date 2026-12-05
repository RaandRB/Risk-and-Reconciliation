# RandR: how to work in this repo

Synthetic multi-asset market, full-revaluation risk and NAV reconciliation. Spec: `SPEC.md`. Plan & outputs: `README.md`.
Decisions: `workbench/decisions.yaml` (the dashboard's Decisions view).

## How work flows (workbench)

Decide, then plan, then build: `scope` -> `record` -> `research` -> `record` -> `design` -> `brief` (user approves) -> `build` (a part per session) -> `audit` where planned (user picks fixes) -> `build ... fix` -> next part ... -> `spec`.
The dashboard is `workbench` at http://localhost:8765; long reads go in `workbench/notes/` and are linked as `/doc/<path>`.

- `workbench/decisions.yaml` is the only place a decision is made; SPEC and README cite card ids (C2 is a curves card, §B8 a SPEC section). `workbench check` must pass.
- All workbench artifacts live under `workbench/` (`designs/`, `briefs/`, `builds/`, `audits/`, `notes/`); one file name per piece of work across designs, briefs, builds and audits.
- Two sides, kept apart: what the system produces goes in `reports/` (and `docs/map.html`); what only explains or documents the work goes in `workbench/notes/`.
- Deferred work goes on README's `## V2` list with a stable id (`V2.7`); everything else cites the id.

## System map

- `docs/map.html` is built by `uv run python scripts/build_map.py` (`--check` writes nothing) from hand-written `docs/map/*.yaml`, the code and `data/`; generator `tools/mapgen/`, schema in `tools/mapgen/model.py`. Never edit the HTML. It is the product only: no audits, decisions, briefs or write-ups.
- A new public function, module, script or output must be placed in `docs/map/*.yaml` in the same change, with a figure in `tools/mapgen/figures.py` for a new output.
- The map is updated at every part, never rebuilt in one go. `uv run python scripts/build_map.py --check` is in `board.checks` so `workbench check` enforces it.

## Tests

- Every new behaviour gets a focused truth test in `tests/test_<module>.py` (known input, known answer), written with the code.
- Test runs, cheapest first:
  - while working, only what you touched: `uv run pytest tests/test_<module>.py`; after a failure, `--lf` first;
  - at a part's end: `uv run pytest -m "not slow"` plus any slow file the part touched;
  - the whole suite, slow tests too, only before a commit or PR and in an audit.
- A test over about 20 s gets `@pytest.mark.slow` (stored data, full scenario runs).
- A known bug you are not fixing gets `@pytest.mark.xfail(strict=True, reason=...)` citing its V2 id. Deleting code deletes its tests.
- `tests/test_imports.py` holds the package order; a new package gets its place there in the design step.
- `tests/test_v2_list.py` runs in well under a second; run it after editing README, SPEC or a page script.

## Where code lives

- Models live in `src/randr/`, one package per object (A1): `conventions -> curves -> forwards/surfaces -> market -> pricing`, then scenarios, risk, explain.
- Every dashboard page uses RandR's look, `docs/style.md` (card A8): inline `style.css("randr")` plus a small page sheet; the market data monitor is the reference page.
- `scripts/build_*.py` only read data, call `src/randr`, and write pages. One-off studies go in `experiments/`. No versioned file names in `reports/`.

## Page builds are slow: never recompute for text

- `scripts/build_curves_surfaces.py` computes figures once (about 4 to 8 minutes) and caches them in `data/_cache/curves_figures.pkl`, keyed on the model code (`src/randr/**`), the script above its `# ---- content` marker, and the data.
- Wording, layout and explainer edits go below the marker and reuse the cache: never pass `--recompute` for text.
- Changing anything in `src/randr` invalidates the cache, so batch model changes and recompute once.
- After a curves build, `uv run python scripts/export_board_numbers.py` refreshes `data/board_numbers.json` and `workbench/board_figs/` from the cache.

## Stored tables in data/derived

- A code change in a table's `DEPS` makes it stale. Re-stamp it instead of rebuilding only after about 20 stored scenario rows (not just the base) come out identical with the new code, and record that in the build note; otherwise rebuild or ask.

## Git

- Branch per stage off `main`; PR per card. Commit only when asked. No AI co-author or "Generated with" lines in commits or PRs.
