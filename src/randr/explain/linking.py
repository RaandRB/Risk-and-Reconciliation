"""Carino geometric multi-period linking (E6, §A2) alongside exact cumulative SEK P&L."""
from __future__ import annotations

import numpy as np
import pandas as pd

COMPONENTS = ("price", "fx", "carry", "settle", "other", "contrib")


def _log1p_over_x(x: float) -> float:
    if abs(x) < 1e-8:
        return 1.0 - x / 2.0 + (x * x) / 3.0
    return float(np.log1p(x) / x)


def carino_factors(r: np.ndarray) -> np.ndarray:
    """Carino daily smoothing factors k_t = [ln(1+r_t)/r_t] / [ln(1+R)/R] with R = prod(1+r_t) - 1."""
    arr = np.asarray(r, dtype=float)
    if arr.size == 0:
        return arr.copy()
    R = float(np.prod(1.0 + arr) - 1.0)
    den = _log1p_over_x(R)
    num = np.array([_log1p_over_x(float(x)) for x in arr], dtype=float)
    return num / den


def link_period(l1_df: pd.DataFrame, group_by: list[str] | str) -> pd.DataFrame:
    """Link daily Level 1 contributions over l1_df's window via Carino (%) alongside exact cumulative SEK P&L."""
    keys = [group_by] if isinstance(group_by, str) else list(group_by)
    df = l1_df.copy()
    daily_r = df.groupby("date", sort=True)["contrib"].sum()
    k_map = pd.Series(carino_factors(daily_r.to_numpy()), index=daily_r.index)
    k = df["date"].map(k_map).to_numpy(dtype=float)

    agg_cols = {}
    for c in COMPONENTS:
        df[f"_{c}_linked"] = k * df[c].to_numpy(dtype=float)
        df[f"_{c}_sek"] = df[c].to_numpy(dtype=float) * df["nav_prev"].to_numpy(dtype=float)
        agg_cols[c] = (f"_{c}_linked", "sum")
        agg_cols[f"{c}_sek"] = (f"_{c}_sek", "sum")
    df["_flow_sek"] = df["flow"].to_numpy(dtype=float) * df["nav_prev"].to_numpy(dtype=float)
    agg_cols["flow_sek"] = ("_flow_sek", "sum")
    agg_cols["pnl_sek"] = ("pnl_sek", "sum")

    if not keys:
        out = pd.DataFrame({col: [df[src].agg(fn)] for col, (src, fn) in agg_cols.items()})
    else:
        out = df.groupby(keys, sort=True, as_index=False).agg(**agg_cols)
    return out
