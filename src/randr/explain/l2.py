"""Level 2 Shapley factor attribution (E2, E3, E4, E5): decomposes Level 1 Price return into active market-factor groups."""
from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from randr.book import Book, State, load_book, state as build_state, to_sek
from randr.canonical import derived
from randr.market.market import assemble_market, build_market, fit_curves
from randr.market.snapshot import Snapshot, load_snapshot
from randr.pricing.bergomi import load_bergomi
from randr.pricing.book import PRICERS
from randr.pricing.ctx import PricingContext
from randr.pricing.instruments import T_of
from randr.pricing.slv import STEPS_PER_YEAR

from .l1 import _bond_accrued

ROOT = "data/canonical"
GROUPS: tuple[str, ...] = ("Time", "Spot", "Rates", "Vol", "ZSpread", "Div", "FX")
ACTIVE: dict[str, tuple[str, ...]] = {
    "CASH": (),
    "INDEX": ("Spot",),
    "BOND": ("Time", "Rates", "ZSpread"),
    "IRS": ("Time", "Rates"),
    "OPT": ("Time", "Spot", "Rates", "Vol", "Div"),
    "BARRIER": ("Time", "Spot", "Rates", "Vol", "Div"),
    "VARSWAP": ("Time", "Spot", "Rates", "Vol", "Div"),
    "VOLSWAP": ("Time", "Spot", "Rates", "Vol", "Div"),
    "BASKET": ("Time", "Spot", "Rates", "Vol", "Div", "FX"),
}
DET_TYPES = frozenset({"CASH", "INDEX", "BOND", "IRS", "OPT", "VARSWAP"})
MC_TYPES = frozenset({"BARRIER", "VOLSWAP", "BASKET"})


@dataclass
class DayMarkets:
    """Pre-computed 4 curve fits (Time x Rates) and 2 surface fits (Vol) for one daily transition."""
    snap_prev: Snapshot
    snap_t: Snapshot
    mk_prev: object
    mk_t: object
    fits: dict[tuple[bool, bool], dict]
    surfs: dict[bool, dict]

    def market(
        self,
        time_on: bool,
        spot_on: bool,
        rates_on: bool,
        vol_on: bool,
        z_on: bool,
        div_on: bool,
        fx_on: bool,
    ):
        s0, s1 = self.snap_prev, self.snap_t
        snap = replace(
            s0,
            date=s1.date if time_on else s0.date,
            spots=s1.spots if spot_on else s0.spots,
            par=s1.par if rates_on else s0.par,
            vols=s1.vols if vol_on else s0.vols,
            div_pts=s1.div_pts if div_on else s0.div_pts,
            profile=s1.profile if div_on else s0.profile,
            fx=s1.fx if fx_on else s0.fx,
        )
        z = self.mk_t.z if z_on else self.mk_prev.z
        return assemble_market(snap, self.fits[(time_on, rates_on)], z, self.surfs[vol_on])


def prepare_day(snap_prev: Snapshot, snap_t: Snapshot, mk_prev=None, mk_t=None) -> DayMarkets:
    """Pre-compute the 4 curve fits and 2 surface fits for a (t-1, t) transition (E3)."""
    mk_prev = mk_prev or build_market(snap_prev)
    mk_t = mk_t or build_market(snap_t)
    fits = {
        (False, False): mk_prev.fits,
        (True, True): mk_t.fits,
        (True, False): fit_curves(replace(snap_prev, date=snap_t.date)),
        (False, True): fit_curves(replace(snap_t, date=snap_prev.date)),
    }
    surfs = {False: mk_prev.surfaces, True: mk_t.surfaces}
    return DayMarkets(snap_prev, snap_t, mk_prev, mk_t, fits, surfs)


def state_for(st_prev: State, st_t: State, time_on: bool, spot_on: bool) -> State:
    """Build State for a Shapley subset: fixings/cash follow Time; var/knocked follow Spot (E2)."""
    return State(
        date=st_t.date if time_on else st_prev.date,
        knocked=st_t.knocked if spot_on else st_prev.knocked,
        var=st_t.var if spot_on else st_prev.var,
        fixings=st_t.fixings if time_on else st_prev.fixings,
        cash=st_t.cash if time_on else st_prev.cash,
        fx0=st_prev.fx0,
    )


def shapley_weights(n: int) -> list[float]:
    """Shapley marginal weights w(k, n) = k!(n-k-1)!/n! for subset sizes k = 0..n-1."""
    nf = math.factorial(n)
    return [math.factorial(k) * math.factorial(n - k - 1) / nf for k in range(n)]


def _clean_value(p, mk, st: State, ctx: PricingContext, qty: float) -> float:
    if p.type == "CASH" or qty == 0.0:
        return 0.0
    if p.type == "INDEX":
        return float(qty * mk.snap.spots[p.terms["underlying_id"]])
    terms = dict(p.terms, id=p.id, ccy=p.ccy)
    local = float(qty * PRICERS[p.type](terms, mk, st, ctx))
    if p.type == "BOND":
        return local - _bond_accrued(p, mk.date.date())
    return local


def _event_tags(
    p,
    mk_prev,
    mk_t,
    st_prev: State,
    st_t: State,
    q0: float,
    q1: float,
    ctx: PricingContext,
    repaired_uids: set[str] | None,
) -> tuple[list[str], PricingContext]:
    tags: list[str] = []
    ctx_p = ctx
    if q1 != q0:
        tags.append("trade")
    exp = p.terms.get("expiry")
    if exp is not None and mk_prev.date.date() < exp <= mk_t.date.date():
        tags.append("expiry")
    if p.type == "BARRIER" and st_t.knocked.get(p.id, False) != st_prev.knocked.get(p.id, False):
        tags.append("knock_in")
    if p.type in ("BARRIER", "VOLSWAP"):
        u = p.terms["underlying_id"]
        T0 = T_of(mk_prev, p.terms["expiry"])
        T1 = T_of(mk_t, p.terms["expiry"])
        n0 = max(int(np.ceil(max(T0, 0.0) * STEPS_PER_YEAR)), 1)
        n1 = max(int(np.ceil(max(T1, 0.0) * STEPS_PER_YEAR)), 1)
        if T0 > 0 and T1 > 0 and n1 != n0:
            tags.append("step_change")
        if ctx.bergomi is None:
            b0 = load_bergomi(u, mk_prev.date)
            b1 = load_bergomi(u, mk_t.date)
            if b1 != b0:
                tags.append("refit")
            ctx_p = replace(ctx, steps=n0, bergomi=b0)
        else:
            ctx_p = replace(ctx, steps=n0)
    if repaired_uids:
        if p.type == "BASKET":
            uids = set(p.terms.get("underlying_ids", ()))
        elif "underlying_id" in p.terms:
            uids = {p.terms["underlying_id"]}
        else:
            uids = set()
        if uids & repaired_uids:
            tags.append("grid_repair")
    return sorted(set(tags)), ctx_p


def decompose_l2_day(
    book: Book,
    snap_prev: Snapshot,
    st_prev: State,
    snap_t: Snapshot,
    st_t: State,
    l1_day: pd.DataFrame,
    ctx: PricingContext | None = None,
    mk_prev=None,
    mk_t=None,
    repaired_uids: set[str] | None = None,
) -> pd.DataFrame:
    """Compute exact active-group Shapley attribution for every position on one daily transition."""
    ctx = ctx or PricingContext()
    dm = prepare_day(snap_prev, snap_t, mk_prev=mk_prev, mk_t=mk_t)
    l1_idx = l1_day.set_index("id") if "id" in l1_day.columns else l1_day
    t_ts = pd.Timestamp(snap_t.date).normalize()

    # Cache (subset_tuple) -> (Market, State) across instruments sharing active groups
    mk_cache: dict[tuple[bool, ...], tuple[object, State]] = {}

    def _get_ms(flags: tuple[bool, ...]):
        if flags not in mk_cache:
            t_on, s_on, r_on, v_on, z_on, d_on, fx_on = flags
            mk_cache[flags] = (
                dm.market(t_on, s_on, r_on, v_on, z_on, d_on, fx_on),
                state_for(st_prev, st_t, t_on, s_on),
            )
        return mk_cache[flags]

    rows = []
    for p in book.positions:
        r1 = l1_idx.loc[p.id]
        nav_prev = float(r1["nav_prev"])
        price_l1 = float(r1["price"])
        fx_t = float(r1["fx_rate"])
        q0 = float(r1["qty_prev"])
        q1 = float(r1["qty"])
        tags, ctx_p = _event_tags(p, dm.mk_prev, dm.mk_t, st_prev, st_t, q0, q1, ctx, repaired_uids)

        active = ACTIVE[p.type]
        n = len(active)
        phis = {g: 0.0 for g in GROUPS}
        if n > 0:
            weights = shapley_weights(n)
            g_idx = [GROUPS.index(g) for g in active]
            vals = np.zeros(1 << n, dtype=float)
            for mask in range(1 << n):
                flags = [False] * 7
                for bit, gi in enumerate(g_idx):
                    if mask & (1 << bit):
                        flags[gi] = True
                mk_s, st_s = _get_ms(tuple(flags))
                vals[mask] = _clean_value(p, mk_s, st_s, ctx_p, q0)

            scale = fx_t / nav_prev
            for bit, g in enumerate(active):
                step = 1 << bit
                phi = 0.0
                for mask in range(1 << n):
                    if not (mask & step):
                        k = mask.bit_count()
                        phi += weights[k] * (vals[mask | step] - vals[mask])
                phis[g] = float(phi * scale)

        explained = float(sum(phis.values()))
        unexplained = float(price_l1 - explained)
        rows.append(
            dict(
                date=t_ts,
                id=p.id,
                type=p.type,
                ccy=p.ccy,
                nav_prev=nav_prev,
                price_l1=price_l1,
                **phis,
                explained=explained,
                unexplained=unexplained,
                unexplained_bp=unexplained * 1e4,
                tags=",".join(tags),
            )
        )
    return pd.DataFrame(rows)


def check_l2_tolerances(l2_df: pd.DataFrame, det_bp: float = 0.05, mc_bp: float = 10.0) -> None:
    """Assert E5 per-instrument Level 2 unexplained tolerances (< 0.05 bp det non-event, < 10 bp MC)."""
    det = l2_df[l2_df["type"].isin(DET_TYPES) & (l2_df["tags"] == "")]
    if len(det):
        max_det = float(det["unexplained_bp"].abs().max())
        if max_det >= det_bp:
            worst = det.loc[det["unexplained_bp"].abs().idxmax()]
            raise AssertionError(
                f"Deterministic non-event unexplained {max_det:.4f} bp >= {det_bp} bp "
                f"({worst['date']} {worst['id']})"
            )
    mc = l2_df[l2_df["type"].isin(MC_TYPES) & (~l2_df["tags"].str.contains("refit|step_change|expiry|trade", na=False))]
    if len(mc):
        max_mc = float(mc["unexplained_bp"].abs().max())
        if max_mc >= mc_bp:
            worst = mc.loc[mc["unexplained_bp"].abs().idxmax()]
            raise AssertionError(
                f"MC non-event unexplained {max_mc:.4f} bp >= {mc_bp} bp "
                f"({worst['date']} {worst['id']})"
            )


def _worker_day(args):
    t_prev, t, l1_day, book, ctx, root, repaired_uids = args
    snap_prev = load_snapshot(t_prev, root=root)
    snap_t = load_snapshot(t, root=root)
    st_prev = build_state(book, t_prev, root=root)
    st_t = build_state(book, t, root=root)
    return decompose_l2_day(
        book, snap_prev, st_prev, snap_t, st_t, l1_day, ctx=ctx, repaired_uids=repaired_uids
    )


def run_l2(
    book: Book | None = None,
    l1_df: pd.DataFrame | None = None,
    ctx: PricingContext | None = None,
    max_workers: int | None = None,
    root: str = ROOT,
    checkpoint_dir: Path | None = Path("data/_cache/explain_l2_days"),
) -> pd.DataFrame:
    """Run Level 2 Shapley across all transitions in explain_l1 using a process pool with resumable per-day checkpointing."""
    book = book or load_book()
    ctx = ctx or PricingContext()
    if l1_df is None:
        l1_df = derived.read("explain_l1")

    vg = derived.read("vol_grid")
    vg["date"] = pd.to_datetime(vg["date"]).dt.normalize()
    repaired_map = {
        d: set(g.loc[g["repaired"], "uid"])
        for d, g in vg.groupby("date")
        if g["repaired"].any()
    }
    common_dates = sorted(vg.groupby("date")["uid"].nunique().loc[lambda s: s == 3].index)
    t_list = sorted(pd.to_datetime(l1_df["date"]).dt.normalize().unique())
    idx_map = {d: i for i, d in enumerate(common_dates)}

    done_dfs: list[pd.DataFrame] = []
    done_dates: set[pd.Timestamp] = set()
    if checkpoint_dir is not None and checkpoint_dir.exists():
        for fp in sorted(checkpoint_dir.glob("*.parquet")):
            df_d = pd.read_parquet(fp)
            if len(df_d):
                df_d["date"] = pd.to_datetime(df_d["date"]).dt.normalize()
                done_dates.update(df_d["date"].unique())
                done_dfs.append(df_d)

    tasks = []
    for t in t_list:
        if t in done_dates:
            continue
        i = idx_map[t]
        if i == 0:
            continue
        t_prev = common_dates[i - 1]
        l1_day = l1_df[pd.to_datetime(l1_df["date"]).dt.normalize() == t]
        rep = repaired_map.get(t_prev, set()) | repaired_map.get(t, set())
        tasks.append((t_prev, t, l1_day, book, ctx, root, rep))

    if tasks:
        if checkpoint_dir is not None:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
        workers = max_workers or min(len(tasks), os.cpu_count() or 4)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_worker_day, task): task[1] for task in tasks}
            for fut in as_completed(futs):
                t_day = futs[fut]
                day_df = fut.result()
                done_dfs.append(day_df)
                if checkpoint_dir is not None:
                    day_df.to_parquet(checkpoint_dir / f"{t_day:%Y-%m-%d}.parquet", index=False)

    out = pd.concat(done_dfs, ignore_index=True).sort_values(["date", "id"]).reset_index(drop=True)
    return out
