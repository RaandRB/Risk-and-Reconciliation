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
