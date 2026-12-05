"""Level 1 accounting decomposition (E1, E5, §A2): model-free CaseStudy split of daily NAV return."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from randr.book import Book, State, position_flows
from randr.canonical import market as canon
from randr.conventions.instruments import BondTerms
from randr.curves.bonds import bond_cashflows
from randr.pricing.book import value as value_book
from randr.pricing.ctx import PricingContext

ROOT = "data/canonical"


def _bond_accrued(p, d: dt.date) -> float:
    tm = p.terms
    bt = BondTerms(tm["coupon"] * 100, tm["maturity_date"], p.ccy, tm.get("coupon_freq", 1), tm.get("issue_date"))
    return float(p.qty(d) / 100.0 * float(bond_cashflows(bt, d).accrued))


def position_terms(book: Book, mk, st: State, ctx: PricingContext | None = None) -> pd.DataFrame:
    """Book valuation on mk.date with accrued_interest and clean_market_value in native currency."""
    df = value_book(book, mk, st, ctx)
    d = mk.date.date()
    acc = [_bond_accrued(p, d) if p.type == "BOND" else 0.0 for p in book.positions]
    df["accrued_interest"] = acc
    df["clean_market_value"] = df["local"] - df["accrued_interest"]
    return df


def _settled_by_position(
    book: Book,
    t_prev: pd.Timestamp,
    t: pd.Timestamp,
    spots: dict,
    fixings: dict,
    ex_div: dict[str, float] | None = None,
    div_pts: pd.DataFrame | None = None,
    close: pd.DataFrame | None = None,
    root: str = ROOT,
) -> tuple[dict[str, float], dict[str, float]]:
    """Native-currency (settlements, index trade cash flows) per position id in (t_prev, t]."""
    t_prev = pd.Timestamp(t_prev).normalize()
    t = pd.Timestamp(t).normalize()
    t_prev_d, t_d = t_prev.date(), t.date()
    settled: dict[str, float] = {}
    trade_cash: dict[str, float] = {}
    if t_prev >= t:
        return settled, trade_cash

    if div_pts is None:
        div_pts = pd.DataFrame()
        close_df = pd.DataFrame() if close is None else close
        if ex_div is None and book.of_type("INDEX", "OPT"):
            try:
                ix = canon.load(root, "index_eod", start=t_prev - pd.Timedelta(days=10), end=t)
                if len(ix):
                    div_pts = ix.pivot_table(index="date", columns="instrument_id", values="dividend_points").sort_index()
                    if close is None:
                        close_df = ix.pivot_table(index="date", columns="instrument_id", values="close").sort_index()
            except FileNotFoundError:
                pass
    else:
        close_df = pd.DataFrame() if close is None else close

    for _, pid, _, amt in position_flows(
        book, fixings, t_prev, t, close_df, div_pts, spots=spots, ex_div=ex_div
    ):
        settled[pid] = settled.get(pid, 0.0) + amt

    for p in book.positions:
        if p.type == "INDEX":
            u = p.terms["underlying_id"]
            for d_lot, q_lot in p.lots[1:]:
                if t_prev_d < d_lot <= t_d:
                    if d_lot == t_d and u in spots:
                        px = float(spots[u])
                    elif u in close_df.columns and len(close_df[u].loc[:pd.Timestamp(d_lot)].dropna()):
                        px = float(close_df[u].loc[:pd.Timestamp(d_lot)].dropna().iloc[-1])
                    else:
                        px = float(spots[u])
                    trade_cash[p.id] = trade_cash.get(p.id, 0.0) + q_lot * px
    return settled, trade_cash


def decompose_from_terms(
    book: Book,
    pos_prev: pd.DataFrame,
    t_prev: pd.Timestamp,
    pos: pd.DataFrame,
    t: pd.Timestamp,
    spots: dict,
    fixings: dict,
    nav_prev: float | None = None,
    ex_div: dict[str, float] | None = None,
    div_pts: pd.DataFrame | None = None,
    close: pd.DataFrame | None = None,
    root: str = ROOT,
) -> pd.DataFrame:
    """CaseStudy Level 1 decomposition from pre-computed position_terms DataFrames."""
    p0 = pos_prev.set_index("id") if "id" in pos_prev.columns else pos_prev
    p1 = pos.set_index("id") if "id" in pos.columns else pos
    nav_p = float(p0["sek"].sum()) if nav_prev is None else float(nav_prev)
    nav_t = float(p1["sek"].sum())

    settled_pos, trade_pos = _settled_by_position(
        book, t_prev, t, spots, fixings, ex_div=ex_div, div_pts=div_pts, close=close, root=root
    )

    settled_ccy: dict[str, float] = {}
    trade_ccy: dict[str, float] = {}
    for p in book.positions:
        if p.id in settled_pos:
            settled_ccy[p.ccy] = settled_ccy.get(p.ccy, 0.0) + settled_pos[p.id]
        if p.id in trade_pos:
            trade_ccy[p.ccy] = trade_ccy.get(p.ccy, 0.0) + trade_pos[p.id]

    rows = []
    for p in book.positions:
        r0 = p0.loc[p.id]
        r1 = p1.loc[p.id]
        fx0, fx1 = float(r0["fx"]), float(r1["fx"])
        loc0, loc1 = float(r0["local"]), float(r1["local"])
        cln0, cln1 = float(r0["clean_market_value"]), float(r1["clean_market_value"])
        acc0, acc1 = float(r0["accrued_interest"]), float(r1["accrued_interest"])
        q0, q1 = float(r0["qty"]), float(r1["qty"])
        dmv_sek = float(r1["sek"]) - float(r0["sek"])

        fx_contrib = loc0 * (fx1 - fx0) / nav_p

        if p.type == "CASH":
            s_in = settled_ccy.get(p.ccy, 0.0)
            t_out = trade_ccy.get(p.ccy, 0.0)
            on_int = (loc1 - loc0) - s_in + t_out
            price_c = 0.0
            carry_c = on_int * fx1 / nav_p
            settle_c = s_in * fx1 / nav_p
            flow_c = -t_out * fx1 / nav_p
        else:
            s_out = settled_pos.get(p.id, 0.0)
            t_in = trade_pos.get(p.id, 0.0)
            if q1 != q0 and p.type == "INDEX":
                px1 = float(spots[p.terms["underlying_id"]])
                px0 = cln0 / q0 if q0 else px1
                price_c = q0 * (px1 - px0) * fx1 / nav_p
                flow_c = t_in * fx1 / nav_p
            else:
                price_c = (cln1 - cln0) * fx1 / nav_p
                flow_c = 0.0
            carry_c = ((acc1 - acc0) + s_out) * fx1 / nav_p
            settle_c = -s_out * fx1 / nav_p

        other_c = dmv_sek / nav_p - (price_c + fx_contrib + carry_c + settle_c + flow_c)
        contrib_c = price_c + fx_contrib + carry_c + settle_c + other_c
        rows.append(
            dict(
                date=pd.Timestamp(t),
                id=p.id,
                type=p.type,
                ccy=p.ccy,
                qty_prev=q0,
                qty=q1,
                local_prev=loc0,
                local=loc1,
                clean_prev=cln0,
                clean=cln1,
                accrued_prev=acc0,
                accrued=acc1,
                fx_prev=fx0,
                fx_rate=fx1,
                sek_prev=float(r0["sek"]),
                sek=float(r1["sek"]),
                nav_prev=nav_p,
                nav=nav_t,
                nav_share=float(r1["nav_share"]),
                bench_local=float(r1["bench_local"]),
                price=float(price_c),
                fx=float(fx_contrib),
                carry=float(carry_c),
                settle=float(settle_c),
                flow=float(flow_c),
                other=float(other_c),
                contrib=float(contrib_c),
                total=float(contrib_c + flow_c),
                pnl_sek=float(dmv_sek),
            )
        )
    return pd.DataFrame(rows)


def decompose_day(
    book: Book,
    mk_prev,
    st_prev: State,
    mk,
    st: State,
    nav_prev: float | None = None,
    ctx: PricingContext | None = None,
    ex_div: dict[str, float] | None = None,
    root: str = ROOT,
) -> pd.DataFrame:
    """CaseStudy Level 1 accounting decomposition of daily NAV return (SPEC §A2, E1, E5)."""
    pos_prev = position_terms(book, mk_prev, st_prev, ctx)
    pos = position_terms(book, mk, st, ctx)
    return decompose_from_terms(
        book, pos_prev, mk_prev.date, pos, mk.date, mk.snap.spots, st.fixings,
        nav_prev=nav_prev, ex_div=ex_div, root=root,
    )


def _terms_for_day(args: tuple) -> tuple[pd.Timestamp, pd.DataFrame, dict]:
    d, root = args
    from randr.book import load_book, state
    from randr.market.market import build_market
    from randr.market.snapshot import load_snapshot

    book = load_book()
    mk = build_market(load_snapshot(d, root=root))
    st = state(book, d, root=root)
    return pd.Timestamp(d), position_terms(book, mk, st), dict(mk.snap.spots)


def run_l1(
    start: str = "2025-12-01",
    end: str = "2026-11-27",
    root: str = ROOT,
    max_workers: int = 8,
    save: bool = True,
) -> pd.DataFrame:
    """Compute Level 1 decomposition across all business days in [start, end], assert reconciliation, and store."""
    from concurrent.futures import ProcessPoolExecutor
    from randr.book import load_book, state
    from randr.canonical import derived

    book = load_book()
    vg = derived.read("vol_grid", start=start, end=end)
    counts = vg.groupby("date")["uid"].nunique()
    dates = sorted(pd.to_datetime(counts[counts == 3].index))
    ix = canon.load(root, "index_eod", start=start, end=end)
    close = ix.pivot_table(index="date", columns="instrument_id", values="close").sort_index()
    div_pts = ix.pivot_table(index="date", columns="instrument_id", values="dividend_points").sort_index()
    fixings = state(book, dates[-1], root=root).fixings

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_terms_for_day, [(d, root) for d in dates]))

    frames = []
    for (d0, pos0, _), (d1, pos1, spots1) in zip(results[:-1], results[1:]):
        frames.append(
            decompose_from_terms(book, pos0, d0, pos1, d1, spots1, fixings, div_pts=div_pts, close=close, root=root)
        )
    out = pd.concat(frames, ignore_index=True)
    assert_l1_reconciles(out)
    if save:
        derived.write("explain_l1", out)
    return out


def assert_l1_reconciles(df: pd.DataFrame, tol: float = 1e-10) -> None:
    """Assert |NAV_return - (sum(contrib) + sum(flow))| < tol on every day."""
    groups = df.groupby("date") if "date" in df.columns else [(None, df)]
    for d, g in groups:
        nav_p = float(g["nav_prev"].iloc[0])
        nav_ret = float(g["sek"].sum() - g["sek_prev"].sum()) / nav_p
        explained = float(g["contrib"].sum() + g["flow"].sum())
        gap = abs(nav_ret - explained)
        assert gap < tol, f"Level 1 reconciliation gap {gap:.3e} >= {tol:.3e} on {d}"
