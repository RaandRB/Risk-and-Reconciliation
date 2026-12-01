"""The page cache key must change when any model code changes: every randr module the page script imports
lives under src/randr, and the key hashes all of src/randr."""
from __future__ import annotations

import ast
from pathlib import Path

SCRIPT = Path("scripts/build_curves_surfaces.py")


def test_key_covers_all_randr_imports():
    src = SCRIPT.read_text()
    mods = {n.module for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("randr")}
    assert mods, "expected the page to import its models from randr"
    for m in mods:
        p = Path("src", *m.split("."))
        assert p.with_suffix(".py").exists() or (p / "__init__.py").exists(), m
    key = src[src.index("def _compute_key"):].split("\ndef ", 1)[0]
    assert 'rglob("*.py")' in key and "randr" in key


# Functions allowed above the page's content marker (design 2026-12-01-stage2-risk, "nothing half-moved"): figure and SVG
# helpers, plus page helpers whose src/randr home comes in a later part. Each part removes its names from LATER.
FIGURE = {"svg_lines", "svg_hist", "figures"}
LATER: dict[int, set[str]] = {}


# What data/derived or the market object already computes: figures() reads these, it does not call them (audit of part 2, M5).
COVERED = {"fit_svi_jw", "pv_divs", "forward", "implied_yield", "div_profile", "fit_proj", "zspread", "bond_cashflows", "bond_flows"}


def test_figures_calls_no_model_the_market_object_covers():
    tree = ast.parse(SCRIPT.read_text())
    fig = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "figures")
    called = {c.func.id if isinstance(c.func, ast.Name) else getattr(c.func, "attr", "") for c in ast.walk(fig) if isinstance(c, ast.Call)}
    assert not called & COVERED, f"figures() calls {sorted(called & COVERED)}: read them from MKT / SNAP / data/derived"
    assert not any(isinstance(n, ast.ImportFrom) and (n.module or "").startswith("randr.forwards") for n in ast.walk(tree)), "forwards come from MKT.index_fwd"


def test_only_allowed_functions_above_marker():
    src = SCRIPT.read_text()
    top = src[: src.index("# ------------------------------------------------------------------ content")]
    defs = {n.name for n in ast.parse(top).body if isinstance(n, ast.FunctionDef)}
    allowed = FIGURE.union(*LATER.values())
    assert not defs - allowed, f"model code above the marker: {sorted(defs - allowed)}"
