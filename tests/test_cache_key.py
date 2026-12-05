"""The page cache key must change when any model code changes: every randr module the page script imports
lives under src/randr, and the key hashes all of src/randr."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

SCRIPT = Path("scripts/build_curves_surfaces.py")
RISK = Path("scripts/build_risk.py")
PAGES = [SCRIPT, RISK]


@pytest.mark.parametrize("script", PAGES, ids=lambda p: p.stem)
def test_key_covers_all_randr_imports(script):
    src = script.read_text()
    mods = {n.module for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("randr")}
    assert mods, "expected the page to import its models from randr"
    for m in mods:
        p = Path("src", *m.split("."))
        assert p.with_suffix(".py").exists() or (p / "__init__.py").exists(), m
    key = src[src.index("def _compute_key"):].split("\ndef ", 1)[0]
    assert ('rglob("*.py")' in key or "key_files(" in key) and "randr" in key


@pytest.mark.parametrize("script", PAGES, ids=lambda p: p.stem)
def test_key_skips_page_code_and_figures_import_none(script):
    """randr.dashboard only renders, so a look change must not recompute figures; figures() must then not use it."""
    src = script.read_text()
    key = src[src.index("def _compute_key"):].split("\ndef ", 1)[0]
    if "def key_files" in src:      # the rule is its own function: tested on paths, below
        assert "key_files(" in key
    else:
        assert '"dashboard" not in p.parts' in key
    tree = ast.parse(src)
    fig = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "figures")
    assert "style." not in ast.unparse(fig), "figures() uses randr.dashboard, which the key does not hash"


# Functions allowed above the page's content marker (design 2026-12-01-stage2-risk, "nothing half-moved"): figure and SVG
# helpers, plus page helpers whose src/randr home comes in a later part. Each part removes its names from LATER.
FIGURE = {"svg_lines", "svg_hist", "figures"}
LATER: dict[int, set[str]] = {}


# What data/derived or the market object already computes: figures() reads these, it does not call them (audit of part 2, M5).
COVERED = {"fit_svi_jw", "pv_divs", "forward", "implied_yield", "div_profile", "fit_proj", "zspread", "bond_cashflows", "bond_flows"}


@pytest.mark.parametrize("script", PAGES, ids=lambda p: p.stem)
def test_figures_calls_no_model_the_market_object_covers(script):
    tree = ast.parse(script.read_text())
    fig = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "figures")
    called = {c.func.id if isinstance(c.func, ast.Name) else getattr(c.func, "attr", "") for c in ast.walk(fig) if isinstance(c, ast.Call)}
    assert not called & COVERED, f"figures() calls {sorted(called & COVERED)}: read them from MKT / SNAP / data/derived"
    assert not any(isinstance(n, ast.ImportFrom) and (n.module or "").startswith("randr.forwards") for n in ast.walk(tree)), "forwards come from MKT.index_fwd"


@pytest.mark.parametrize("script", PAGES, ids=lambda p: p.stem)
def test_only_allowed_functions_above_marker(script):
    src = script.read_text()
    top = src[: src.index("# ------------------------------------------------------------------ content")]
    defs = {n.name for n in ast.parse(top).body if isinstance(n, ast.FunctionDef)}
    allowed = (FIGURE | {"_sens_tables"} if script == RISK else FIGURE).union(*LATER.values())
    assert not defs - allowed, f"model code above the marker: {sorted(defs - allowed)}"


def test_key_files_skip_dashboard_below_the_root_only(tmp_path):
    """I3: a parent directory named 'dashboard' must not drop the whole tree from the key; a 'dashboard' package under the root is skipped."""
    import sys
    sys.path.insert(0, str(Path("scripts")))
    import build_risk as R
    root = tmp_path / "dashboard" / "src" / "randr"
    for rel in ("a.py", "risk/b.py", "dashboard/c.py", "dashboard/css/d.py"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("x = 1\n")
    assert [p.relative_to(root).as_posix() for p in R.key_files(root)] == ["a.py", "risk/b.py"]
