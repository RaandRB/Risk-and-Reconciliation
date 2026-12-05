"""Stage 3 diagnostics, Taylor cross-check, model reserve, and report data builder (layer 9)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from randr.canonical import derived
from randr.explain.l2 import GROUPS
from randr.explain.linking import COMPONENTS, link_period
from randr.risk.taylor import taylor_pnl
from randr.scenarios.factors import factor_panel
from randr.scenarios.vol import vol_pca
from randr.surfaces.grid import GKM

LARGE_MOVE_BP = 50.0


def hygiene_checks(l1_df: pd.DataFrame, l2_df: pd.DataFrame, large_move_bp: float = LARGE_MOVE_BP) -> dict:
    """Daily hygiene checks across the explain window: stale prices, sign flips, large moves, barrier hits, trades/expiries."""
    df = l1_df.sort_values(["date", "id"]).copy()
    tags_map = l2_df.set_index(["date", "id"])["tags"] if not l2_df.empty else pd.Series(dtype=str)

    # Stale prices: active non-cash position with identical non-zero local price on consecutive days
    active = (df["type"] != "CASH") & (df["qty"] != 0) & (df["qty"] == df["qty_prev"])
    nonzero = (df["local"] != 0.0) | (df["local_prev"] != 0.0)
    stale_mask = active & nonzero & (df["local"] == df["local_prev"])
    stale = df.loc[stale_mask, ["date", "id", "type", "ccy", "local", "fx_rate"]].copy()

    # Sign flips: active non-cash position whose local MTM changes sign
    flip_mask = active & ((df["local"] * df["local_prev"]) < 0.0)
    flips = df.loc[flip_mask, ["date", "id", "type", "ccy", "local_prev", "local"]].copy()

    # Large moves: |price + fx| > threshold in bp of NAV_{t-1}
    df["move_bp"] = (df["price"] + df["fx"]) * 1e4
    large_mask = (df["type"] != "CASH") & (df["move_bp"].abs() > large_move_bp)
    large = (
        df.loc[large_mask, ["date", "id", "type", "ccy", "price", "fx", "move_bp", "pnl_sek"]]
        .assign(abs_bp=lambda x: x["move_bp"].abs())
        .sort_values("abs_bp", ascending=False)
        .drop(columns=["abs_bp"])
    )

    # Barrier hits: knock_in tag in Level 2
    if not l2_df.empty:
        ki_mask = l2_df["tags"].fillna("").str.contains("knock_in")
        barrier_hits = l2_df.loc[ki_mask, ["date", "id", "price_l1", "Spot", "unexplained_bp", "tags"]].copy()
    else:
        barrier_hits = pd.DataFrame(columns=["date", "id", "price_l1", "Spot", "unexplained_bp", "tags"])

    # Entries / exits / trades / expiries
    flow_mask = (df["qty"] != df["qty_prev"]) | (df["flow"].abs() > 1e-12)
    events = df.loc[flow_mask, ["date", "id", "type", "ccy", "qty_prev", "qty", "flow", "pnl_sek"]].copy()
    if not events.empty and not tags_map.empty:
        events["tags"] = [tags_map.get((d, i), "") for d, i in zip(events["date"], events["id"])]
    else:
        events["tags"] = ""

    return {
        "stale": stale.reset_index(drop=True),
        "flips": flips.reset_index(drop=True),
        "large_moves": large.reset_index(drop=True),
        "barrier_hits": barrier_hits.reset_index(drop=True),
        "events": events.reset_index(drop=True),
        "counts": {
            "stale": int(len(stale)),
            "flips": int(len(flips)),
            "large_moves": int(len(large)),
            "barrier_hits": int(len(barrier_hits)),
            "events": int(len(events)),
        },
    }


def model_reserve(l1_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Model reserve (SLV vs BS barrier, Bergomi vs sqrt-variance strike) from stored bench_local in explain_l1."""
    sub = l1_df[l1_df["bench_local"].notna()].sort_values(["id", "date"]).copy()
    if sub.empty:
        empty_cols = ["date", "id", "type", "ccy", "model_local", "bench_local", "reserve_local", "reserve_sek", "fx_rate"]
        return pd.DataFrame(columns=empty_cols), pd.DataFrame()

    sub["model_local"] = sub["local"]
    sub["reserve_local"] = sub["model_local"] - sub["bench_local"]
    sub["reserve_sek"] = sub["reserve_local"] * sub["fx_rate"]

    rows = []
    for pid, g in sub.groupby("id", sort=True):
        g = g.sort_values("date")
        first, last = g.iloc[0], g.iloc[-1]
        rows.append(
            {
                "id": pid,
                "type": str(last["type"]),
                "ccy": str(last["ccy"]),
                "benchmark": "Black-Scholes (closed-form)" if last["type"] == "BARRIER" else "Sqrt(variance strike)",
                "start_reserve_sek": float(first["reserve_sek"]),
                "end_reserve_sek": float(last["reserve_sek"]),
                "change_sek": float(last["reserve_sek"] - first["reserve_sek"]),
                "mean_reserve_sek": float(g["reserve_sek"].mean()),
                "min_reserve_sek": float(g["reserve_sek"].min()),
                "max_reserve_sek": float(g["reserve_sek"].max()),
                "end_model_local": float(last["model_local"]),
                "end_bench_local": float(last["bench_local"]),
                "end_reserve_local": float(last["reserve_local"]),
            }
        )
    summary = pd.DataFrame(rows)
    detail = sub[["date", "id", "type", "ccy", "model_local", "bench_local", "reserve_local", "reserve_sek", "fx_rate"]].reset_index(drop=True)
    return detail, summary


def taylor_crosscheck(
    l1_df: pd.DataFrame,
    l2_df: pd.DataFrame,
    date: str = "2025-12-02",
    sens_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compare 1-day delta-gamma-vega Taylor P&L (from 2025-12-01 sens) against Level 1+2 P&L on `date`."""
    d = pd.Timestamp(date)
    sens = derived.read("sens") if sens_df is None else sens_df
    sens_date = pd.Timestamp(sens["date"].iloc[0])
    fac = sens[sens["kind"] == "factor"].set_index(["name", "position"])

    l1_d = l1_df[l1_df["date"] == d].set_index("id")
    l2_d = l2_df[l2_df["date"] == d].set_index("id")
    if l1_d.empty:
        return pd.DataFrame()

    fp = factor_panel(sens_date.strftime("%Y-%m-%d"), d.strftime("%Y-%m-%d"))
    moves_row = fp.loc[d].to_dict() if d in fp.index else {}

    # Project 1-day log-variance grid changes onto the 2025-12-01 PCA basis
    vg = derived.read("vol_grid", sens_date.strftime("%Y-%m-%d"), d.strftime("%Y-%m-%d"))
    for uid, g in vg.groupby("uid"):
        g = g.sort_values("date")
        if len(g) >= 2:
            w0 = np.asarray(g.iloc[0]["W"]).reshape(GKM.shape).ravel()
            w1 = np.asarray(g.iloc[-1]["W"]).reshape(GKM.shape).ravel()
            vp = vol_pca(uid, end=sens_date.strftime("%Y-%m-%d"))
            scores = (np.log(w1) - np.log(w0)) @ vp.E
            for k in range(vp.npc):
                moves_row[f"vol|{uid}|{k}"] = float(scores[k])

    factors = list(moves_row.keys())
    moves = np.array([[moves_row[f] for f in factors]], dtype=float)
    positions = l1_d.index.tolist()
    tay_sek = taylor_pnl(fac, moves, factors, positions).iloc[0]

    out = pd.DataFrame(
        {
            "id": positions,
            "type": [str(l1_d.loc[p, "type"]) for p in positions],
            "ccy": [str(l1_d.loc[p, "ccy"]) for p in positions],
            "nav_prev": [float(l1_d.loc[p, "nav_prev"]) for p in positions],
            "price_fx_sek": [float((l1_d.loc[p, "price"] + l1_d.loc[p, "fx"]) * l1_d.loc[p, "nav_prev"]) for p in positions],
            "time_sek": [float(l2_d.loc[p, "Time"] * l1_d.loc[p, "nav_prev"]) if p in l2_d.index else 0.0 for p in positions],
            "taylor_sek": [float(tay_sek[p]) for p in positions],
        }
    )
    out["ex_time_sek"] = out["price_fx_sek"] - out["time_sek"]
    out["diff_sek"] = out["ex_time_sek"] - out["taylor_sek"]
    out["diff_bp"] = out["diff_sek"] / out["nav_prev"] * 1e4
    return out


def reconciliation_table(l1_df: pd.DataFrame, l2_df: pd.DataFrame) -> pd.DataFrame:
    """Daily portfolio-level reconciliation across Level 1 accounting and Level 2 Shapley attribution."""
    l1_agg = (
        l1_df.groupby("date", sort=True)
        .agg(
            nav_prev=("nav_prev", "first"),
            nav=("nav", "first"),
            sum_weight_prev=("sek_prev", "sum"),
            price=("price", "sum"),
            fx=("fx", "sum"),
            carry=("carry", "sum"),
            settle=("settle", "sum"),
            flow=("flow", "sum"),
            other=("other", "sum"),
            sum_contrib=("contrib", "sum"),
            pnl_sek=("pnl_sek", "sum"),
        )
        .reset_index()
    )
    l1_agg["sum_weight_prev"] = l1_agg["sum_weight_prev"] / l1_agg["nav_prev"]
    l1_agg["nav_return"] = (l1_agg["nav"] - l1_agg["nav_prev"]) / l1_agg["nav_prev"]
    l1_agg["l1_residual"] = l1_agg["nav_return"] - (l1_agg["sum_contrib"] + l1_agg["flow"])

    l2_agg = (
        l2_df.groupby("date", sort=True)
        .agg(
            **{g: (g, "sum") for g in GROUPS},
            l2_explained=("explained", "sum"),
            l2_unexplained=("unexplained", "sum"),
            l2_unexplained_bp=("unexplained_bp", "sum"),
            max_abs_unexplained_bp=("unexplained_bp", lambda s: float(np.abs(s).max())),
            tags=("tags", lambda s: ",".join(sorted({t for x in s if x for t in str(x).split(",") if t}))),
        )
        .reset_index()
    )
    rec = l1_agg.merge(l2_agg, on="date", how="left")
    return rec


def waterfall_summary(l1_df: pd.DataFrame, l2_df: pd.DataFrame) -> dict:
    """Level 1 -> Level 2 waterfall in Carino-linked % and exact cumulative SEK for a window."""
    linked = link_period(l1_df, [])
    row = linked.iloc[0]
    daily_r = l1_df.groupby("date", sort=True)["contrib"].sum().to_numpy(dtype=float)
    compounded_r = float(np.prod(1.0 + daily_r) - 1.0)

    # Scale Level 2 factor returns with the same Carino factors so L2 sums to linked Price %
    from randr.explain.linking import carino_factors

    d_idx = l1_df.groupby("date", sort=True)["contrib"].sum().index
    k_map = pd.Series(carino_factors(daily_r), index=d_idx)
    k = l2_df["date"].map(k_map).to_numpy(dtype=float)

    l2_pct = {g: float((k * l2_df[g].to_numpy(dtype=float)).sum()) for g in GROUPS}
    l2_pct["unexplained"] = float((k * l2_df["unexplained"].to_numpy(dtype=float)).sum())
    l2_sek = {g: float((l2_df[g].to_numpy(dtype=float) * l2_df["nav_prev"].to_numpy(dtype=float)).sum()) for g in GROUPS}
    l2_sek["unexplained"] = float((l2_df["unexplained"].to_numpy(dtype=float) * l2_df["nav_prev"].to_numpy(dtype=float)).sum())

    return {
        "compounded_return": compounded_r,
        "l1_pct": {c: float(row[c]) for c in COMPONENTS},
        "l1_sek": {c: float(row[f"{c}_sek"]) for c in COMPONENTS},
        "flow_sek": float(row["flow_sek"]),
        "pnl_sek": float(row["pnl_sek"]),
        "l2_pct": l2_pct,
        "l2_sek": l2_sek,
    }


def daily_payload(l1_df: pd.DataFrame, l2_df: pd.DataFrame) -> dict:
    """Compact per-day Level 1 + Level 2 payload for interactive day-to-day inspection in explain.html."""
    merged = l1_df.merge(
        l2_df[["date", "id", *GROUPS, "unexplained", "unexplained_bp", "tags"]],
        on=["date", "id"],
        how="left",
    ).sort_values(["date", "type", "id"])
    days = {}
    for d, g in merged.groupby("date", sort=True):
        ds = d.strftime("%Y-%m-%d")
        nav_prev = float(g["nav_prev"].iloc[0])
        nav = float(g["nav"].iloc[0])
        days[ds] = {
            "nav_prev": nav_prev,
            "nav": nav,
            "ret": float(g["contrib"].sum()),
            "pnl": float(g["pnl_sek"].sum()),
            "l1_sek": {c: float((g[c] * nav_prev).sum()) for c in ("price", "fx", "carry", "other")},
            "l2_sek": {
                **{grp: float((g[grp].fillna(0.0) * nav_prev).sum()) for grp in GROUPS},
                "unexplained": float((g["unexplained"].fillna(0.0) * nav_prev).sum()),
            },
            "rows": [
                {
                    "id": str(r["id"]),
                    "type": str(r["type"]),
                    "ccy": str(r["ccy"]),
                    "price": float(r["price"]),
                    "fx": float(r["fx"]),
                    "carry": float(r["carry"]),
                    "other": float(r["other"]),
                    "contrib": float(r["contrib"]),
                    "pnl_sek": float(r["pnl_sek"]),
                    "Time": float(r["Time"]) if pd.notna(r["Time"]) else 0.0,
                    "Spot": float(r["Spot"]) if pd.notna(r["Spot"]) else 0.0,
                    "Rates": float(r["Rates"]) if pd.notna(r["Rates"]) else 0.0,
                    "Vol": float(r["Vol"]) if pd.notna(r["Vol"]) else 0.0,
                    "ZSpread": float(r["ZSpread"]) if pd.notna(r["ZSpread"]) else 0.0,
                    "Div": float(r["Div"]) if pd.notna(r["Div"]) else 0.0,
                    "FX": float(r["FX"]) if pd.notna(r["FX"]) else 0.0,
                    "unexp_bp": float(r["unexplained_bp"]) if pd.notna(r["unexplained_bp"]) else 0.0,
                    "tags": "" if pd.isna(r["tags"]) else str(r["tags"]),
                }
                for _, r in g.iterrows()
            ],
            "reserve": [
                {
                    "id": str(r["id"]),
                    "model_sek": float(r["local"] * r["fx_rate"]),
                    "bench_sek": float(r["bench_local"] * r["fx_rate"]),
                    "reserve_sek": float((r["local"] - r["bench_local"]) * r["fx_rate"]),
                }
                for _, r in g[g["bench_local"].notna()].iterrows()
            ],
        }
    return days


def build_explain_data(l1_df: pd.DataFrame | None = None, l2_df: pd.DataFrame | None = None) -> dict:
    """Assemble all tables, diagnostics, and summaries for reports/explain.html and its write-up."""
    l1 = derived.read("explain_l1") if l1_df is None else l1_df.copy()
    l2 = derived.read("explain_l2") if l2_df is None else l2_df.copy()
    l1["date"] = pd.to_datetime(l1["date"])
    l2["date"] = pd.to_datetime(l2["date"])

    rec = reconciliation_table(l1, l2)
    last_date = rec["date"].max()
    mtd_start = pd.Timestamp(last_date.year, last_date.month, 1)
    l1_mtd = l1[l1["date"] >= mtd_start]
    l2_mtd = l2[l2["date"] >= mtd_start]

    det_types = {"INDEX", "BOND", "IRS", "OPT", "VARSWAP", "CASH"}
    det_nonevt = l2[l2["type"].isin(det_types) & (l2["tags"].fillna("") == "")]
    mc_rows = l2[~l2["type"].isin(det_types)]
    rec_mtd = rec[rec["date"] >= mtd_start]
    det_mtd = l2_mtd[l2_mtd["type"].isin(det_types) & (l2_mtd["tags"].fillna("") == "")]
    mc_mtd = l2_mtd[~l2_mtd["type"].isin(det_types)]

    reserve_detail, reserve_summary = model_reserve(l1)
    hygiene = hygiene_checks(l1, l2)
    taylor_df = taylor_crosscheck(l1, l2, date="2025-12-02")

    full_wf = waterfall_summary(l1, l2)
    mtd_wf = waterfall_summary(l1_mtd, l2_mtd)

    return {
        "window": {
            "start": rec["date"].min(),
            "end": last_date,
            "n_days": int(len(rec)),
            "mtd_start": l1_mtd["date"].min(),
            "mtd_days": int(l1_mtd["date"].nunique()),
            "nav_start": float(rec.iloc[0]["nav_prev"]),
            "nav_end": float(rec.iloc[-1]["nav"]),
            "cum_return": full_wf["compounded_return"],
            "cum_pnl_sek": float(rec.iloc[-1]["nav"] - rec.iloc[0]["nav_prev"]),
            "mtd_return": mtd_wf["compounded_return"],
            "mtd_pnl_sek": float(l1_mtd["pnl_sek"].sum()),
            "max_l1_residual": float(rec["l1_residual"].abs().max()),
            "max_det_unexplained_bp": float(det_nonevt["unexplained_bp"].abs().max()) if not det_nonevt.empty else 0.0,
            "max_mc_unexplained_bp": float(mc_rows["unexplained_bp"].abs().max()) if not mc_rows.empty else 0.0,
            "max_all_unexplained_bp": float(l2["unexplained_bp"].abs().max()),
            "mtd_nav_start": float(rec_mtd.iloc[0]["nav_prev"]),
            "mtd_nav_end": float(rec_mtd.iloc[-1]["nav"]),
            "mtd_max_l1_residual": float(rec_mtd["l1_residual"].abs().max()),
            "mtd_max_det_unexplained_bp": float(det_mtd["unexplained_bp"].abs().max()) if not det_mtd.empty else 0.0,
            "mtd_max_mc_unexplained_bp": float(mc_mtd["unexplained_bp"].abs().max()) if not mc_mtd.empty else 0.0,
            "mtd_max_all_unexplained_bp": float(l2_mtd["unexplained_bp"].abs().max()),
        },
        "reconciliation": rec,
        "full_wf": full_wf,
        "mtd_wf": mtd_wf,
        "linked_full": {
            "id": link_period(l1, ["id", "type", "ccy"]).sort_values("pnl_sek", ascending=False),
            "type": link_period(l1, ["type"]).sort_values("pnl_sek", ascending=False),
            "ccy": link_period(l1, ["ccy"]).sort_values("pnl_sek", ascending=False),
        },
        "linked_mtd": {
            "id": link_period(l1_mtd, ["id", "type", "ccy"]).sort_values("pnl_sek", ascending=False),
            "type": link_period(l1_mtd, ["type"]).sort_values("pnl_sek", ascending=False),
            "ccy": link_period(l1_mtd, ["ccy"]).sort_values("pnl_sek", ascending=False),
        },
        "hygiene": hygiene,
        "reserve_detail": reserve_detail,
        "reserve_summary": reserve_summary,
        "taylor": taylor_df,
        "daily": daily_payload(l1, l2),
    }
