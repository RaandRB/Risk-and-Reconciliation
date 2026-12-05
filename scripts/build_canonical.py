"""Raw -> canonical: contract universe, cleaned market data, fix log and the generated universe docs.

    uv run python scripts/build_canonical.py [--raw data/raw] [--out data/canonical] [--docs docs/universe.md]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from randr.canonical import docs, market, universe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/canonical")
    ap.add_argument("--docs", default="docs/universe.md")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    t = time.time()
    cleaner = market.Cleaner(raw)
    u = universe.build(raw, cleaner)
    errs = universe.validate(u)
    if errs:
        raise SystemExit("universe invalid:\n  " + "\n  ".join(errs))
    universe.write(u, out)
    print(f"universe: {len(u['instruments']):,} instruments, {len(u['xref']):,} symbol mappings ({time.time() - t:.0f}s)")
    print(u["instruments"].groupby(["type", "status"]).size().unstack(fill_value=0).to_string())
    t = time.time()
    tables, fixes = market.build(raw, u, cleaner)
    first, _ = market.build(raw, u, market.Cleaner(raw, first_print=True), listed=False)   # the data before any correction (A3)
    corr = market.corrections(tables, first)
    market.write(tables, fixes, out, corr)
    print(f"corrections: {len(corr)} values changed after first publication, in {corr.table.nunique() if len(corr) else 0} tables")
    for k, v in tables.items():
        print(f"  {k}: {len(v):,} rows")
    print(f"market: done ({time.time() - t:.0f}s); fixes logged: {fixes.action.value_counts().to_dict()}")
    Path(a.docs).parent.mkdir(parents=True, exist_ok=True)
    Path(a.docs).write_text(docs.render(u, tables, fixes))
    print(f"docs: {a.docs}")


if __name__ == "__main__":
    main()
