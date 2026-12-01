"""The generator's true curves, read back from data/_generator_truth (for truth tests and the curves page).

Only the curve fit's tests and pages read this; models never do.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .simulate import TruthCurve

TRUTH = Path(__file__).resolve().parents[3] / "data" / "_generator_truth"


@lru_cache(maxsize=2)
def _rates(root: str) -> tuple[pd.DataFrame, dict]:
    r = pd.read_parquet(Path(root) / "rates.parquet")
    r["date"] = pd.to_datetime(r["date"])
    p = json.loads((Path(root) / "params.json").read_text())
    return r.set_index(["ccy", "date"]).sort_index(), p


def ois_truth(ccy: str, date, root: Path = TRUTH) -> TruthCurve:
    """The true OIS curve of ccy on date (Nelson-Siegel, curve time ACT/365F from date)."""
    r, p = _rates(str(root))
    row = r.loc[(ccy, pd.Timestamp(date))]
    return TruthCurve(row.b0, row.b1, row.b2, p["rates"]["ccy"][ccy]["ns_lambda"])
