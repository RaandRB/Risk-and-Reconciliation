"""Imports in src/randr go one way (decided A1). Each package has a layer; a package may import only from lower layers
(and itself). A package missing from LAYERS fails the test: placing it is a design decision, made in /design."""
from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "randr"
LAYERS = {
    "conventions": 0,
    "marketdata": 1, "canonical": 2,
    "curves": 3,
    "forwards": 4, "surfaces": 4,
    "market": 5, "book": 5,
    "pricing": 6,
    "scenarios": 7,
    "risk": 8,
    "explain": 9,
    "dashboard": 10,
}


def _imports(path: Path, pkg: str):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    depth = len(path.relative_to(SRC).parts) - 1          # package depth of this module
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:                                 # relative: resolve against this file's package
                base = list(path.relative_to(SRC).parts[:depth])[: max(depth - node.level + 1, 0)]
                names = [".".join(["randr", *base, *(node.module.split(".") if node.module else [])])]
            else:
                names = [node.module or ""]
        else:
            continue
        for n in names:
            parts = n.split(".")
            if parts[0] == "randr" and len(parts) > 1 and parts[1] != pkg:
                yield node.lineno, parts[1]


def test_every_package_has_a_layer():
    pkgs = {p.name for p in SRC.iterdir() if p.is_dir() and (p / "__init__.py").exists()}
    assert not pkgs - LAYERS.keys(), f"give these a layer in LAYERS: {sorted(pkgs - LAYERS.keys())}"


def test_imports_go_one_way():
    bad = []
    for f in SRC.rglob("*.py"):
        parts = f.relative_to(SRC).parts
        if len(parts) < 2 or parts[0] not in LAYERS:
            continue
        pkg = parts[0]
        for line, dep in _imports(f, pkg):
            if dep in LAYERS and LAYERS[dep] >= LAYERS[pkg]:
                bad.append(f"{f.relative_to(SRC)}:{line} imports {dep} (layer {LAYERS[dep]}) from {pkg} (layer {LAYERS[pkg]})")
    assert not bad, "\n" + "\n".join(bad)
