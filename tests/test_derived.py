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
    for table in derived.BATCH:
        deps = {d.split("/")[0] for d in derived.DEPS[table]}
        assert need <= set(deps), f"{table} misses {sorted(need - set(deps))}"
        assert set(deps) <= need, f"{table} lists {sorted(set(deps) - need)} that market does not import"


def test_risk_tables_depend_on_the_import_closure_of_reval():
    need = _closure("risk")
    for table in ("pnl", "base", "sens"):
        have = {d.split("/")[0] for d in derived.DEPS[table]}
        assert need <= have, f"{table} misses {sorted(need - have)}"


def _risk_files(rel: str, seen: set | None = None) -> set[str]:
    """risk/<file>.py and every other risk module it imports, followed through imports."""
    seen = set() if seen is None else seen
    if rel in seen:
        return seen
    seen.add(rel)
    for n in ast.walk(ast.parse((SRC / rel).read_text(encoding="utf-8"))):
        mods = [n.module] if isinstance(n, ast.ImportFrom) and not n.level and n.module else [a.name for a in n.names] if isinstance(n, ast.Import) else []
        for m in mods:
            parts = m.split(".")
            if parts[:2] == ["randr", "risk"] and len(parts) > 2:
                _risk_files(f"risk/{parts[2]}.py", seen)
        if isinstance(n, ast.ImportFrom) and n.module == "randr.risk":
            for a in n.names:
                if (SRC / "risk" / f"{a.name}.py").exists():
                    _risk_files(f"risk/{a.name}.py", seen)
    return seen


def test_the_pnl_key_ignores_the_measures_read_from_it():
    assert "risk/reval.py" in derived.DEPS["pnl"] and "risk" not in derived.DEPS["pnl"]
    assert (SRC / "risk" / "reval.py").exists()


def test_a_risk_file_a_table_imports_is_in_its_key():
    """The key lists risk/reval.py alone: if it (or sensitivities.py) imports another risk module, that module must be listed too."""
    for table, entry in (("pnl", "risk/reval.py"), ("base", "risk/reval.py"), ("sens", "risk/sensitivities.py"),
                         ("backtest", "risk/backtest.py"), ("backtest_factor", "risk/backtest.py"), ("backtest_smoke", "risk/backtest.py")):
        need = _risk_files(entry)
        have = {d for d in derived.DEPS[table] if d.startswith("risk")}
        assert need <= have or "risk" in have, f"{table} misses {sorted(need - have)}"


def test_the_key_moves_with_config_inputs_and_the_lock_file(tmp_path, monkeypatch):
    for f, txt in (("uv.lock", "a"), ("config/params.yaml", "p: 1"), ("config/book.yaml", "b: 1"), ("config/book_rules.yaml", "r: 1")):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text(txt)
    for t in derived.BATCH:
        (tmp_path / "data" / "derived").mkdir(parents=True, exist_ok=True)
        (tmp_path / "data" / "derived" / f"{t}.parquet").write_text("x")
    monkeypatch.setattr(derived, "REPO", tmp_path)
    for edit in ("config/params.yaml", "config/book.yaml", "uv.lock", "data/derived/vol_grid.parquet"):
        derived.code_key.cache_clear()
        k0 = derived.code_key("pnl")
        (tmp_path / edit).write_text("changed")
        derived.code_key.cache_clear()
        assert derived.code_key("pnl") != k0, edit
    derived.code_key.cache_clear()
    k0 = derived.code_key("pnl")
    (tmp_path / "data" / "derived" / "pnl.parquet").write_text("own output")      # a table's own file is not its input
    derived.code_key.cache_clear()
    assert derived.code_key("pnl") == k0
    derived.code_key.cache_clear()
