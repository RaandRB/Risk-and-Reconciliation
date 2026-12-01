"""The derived store (decision A4): a table round-trips, a table written by other code is refused, and the code each table
depends on is the code it imports."""
from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd
import pytest

from randr.canonical import derived

SRC = Path(derived.SRC)
DATA_LAYER = {"canonical"}               # data access, not a model: a change to the data is a rebuild, not a code key


def test_round_trip_and_date_window(tmp_path):
    df = pd.DataFrame(dict(date=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]), x=[1.0, 2.0, 3.0]))
    derived.write("curves", df, root=tmp_path)
    assert derived.read("curves", root=tmp_path).x.tolist() == [1.0, 2.0, 3.0]
    assert derived.read("curves", "2024-01-03", "2024-01-03", root=tmp_path).x.tolist() == [2.0]
    assert derived.dates("curves", tmp_path) == set(df.date)


def test_a_table_from_other_code_is_refused(tmp_path):
    df = pd.DataFrame(dict(date=pd.to_datetime(["2024-01-02"]), x=[1.0]))
    derived.write("curves", df, key="0123456789abcdef", root=tmp_path)
    assert not derived.current("curves", tmp_path)
    assert derived.dates("curves", tmp_path) == set()                      # the batch recomputes it whole
    with pytest.raises(derived.Stale):
        derived.read("curves", root=tmp_path)
    with pytest.raises(FileNotFoundError):
        derived.read("zspread", root=tmp_path)


def test_key_changes_with_the_code_of_its_packages_only(tmp_path, monkeypatch):
    fake = tmp_path / "randr"
    for p in ("curves", "risk"):
        (fake / p).mkdir(parents=True)
        (fake / p / "a.py").write_text("x = 1\n")
    monkeypatch.setattr(derived, "SRC", fake)
    monkeypatch.setitem(derived.DEPS, "curves", ("curves",))
    derived.code_key.cache_clear()
    k0 = derived.code_key("curves")
    (fake / "risk" / "a.py").write_text("x = 2\n")
    derived.code_key.cache_clear()
    assert derived.code_key("curves") == k0                                  # risk is not a dependency
    (fake / "curves" / "a.py").write_text("x = 2\n")
    derived.code_key.cache_clear()
    assert derived.code_key("curves") != k0
    derived.code_key.cache_clear()


def _package_imports(pkg: str) -> set[str]:
    out = set()
    for f in (SRC / pkg).rglob("*.py"):
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(n, ast.ImportFrom) and not n.level and n.module and n.module.startswith("randr."):
                out.add(n.module.split(".")[1])
            elif isinstance(n, ast.Import):
                out |= {a.name.split(".")[1] for a in n.names if a.name.startswith("randr.")}
    return out - {pkg}


def _closure(pkg: str) -> set[str]:
    seen, todo = set(), [pkg]
    while todo:
        p = todo.pop()
        for q in _package_imports(p) - seen - DATA_LAYER - {pkg}:
            seen.add(q)
            todo.append(q)
    return seen | {pkg}


def test_deps_cover_the_import_closure_of_the_batch():
    """Every table is written by code in market, so its key must cover market and everything market imports (canonical aside)."""
    need = _closure("market")
    for table, deps in derived.DEPS.items():
        assert need <= set(deps), f"{table} misses {sorted(need - set(deps))}"
        assert set(deps) <= need, f"{table} lists {sorted(set(deps) - need)} that market does not import"
