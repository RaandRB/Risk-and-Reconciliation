"""Everything the market data monitor knows, computed from data/raw only (never the generator truth)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from randr.marketdata import raw as rw
from randr.marketdata.calendars import Calendars
from randr.marketdata.vendors import DATASETS, local_calendar_for

META = {(d.source, d.dataset): d for d in DATASETS}
LOCAL_TZ = "Europe/Stockholm"

# which monitor section owns a dataset
SECTION = {
    "riksbank": "rates", "nyfed": "rates", "ustreasury": "rates", "swedbankers": "rates", "emmi": "rates", "rateslink": "rates",
    "bondfeed": "bonds", "stoxx": "equity", "spdji": "equity", "nasdaqnordic": "equity", "fxfeed": "fx",
    "eurex": "equity", "cboe": "equity", "cme": "equity",   # listed index derivatives
}
# Exchange settlement files: thousands of series that age and expire. Per-series time-series checks don't fit them
# (cheap options triple in a day for real); chains are checked cross-sectionally in the canonical build instead.
EXCHANGE_SETTLEMENTS = {"daily_settlement", "spx_settlement", "eod_settlement", "derivatives_settlement"}


def section_of(tag: str) -> str:
    src, ds = tag.split("/")
    if src == "ecb":
        return "fx" if ds == "fx_reference" else "rates"
    if src == "volfeed":
        return "vol" if ds == "equity_vol_surface" else "equity"
    return SECTION[src]


def _strike(s):
    return "" if s < 0 else f"{s:g}%"


@dataclass
class Arrival:
    tag: str
    label: str
    status: str          # on time | late | missing | not due
    today_h: float | None
    p10_h: float
    p50_h: float
    p90_h: float


class MarketData:
    def __init__(self, root: Path):
        self.root = root
        self.raw: dict[tuple[str, str], pd.DataFrame] = {}
        self.cur: dict[tuple[str, str], pd.DataFrame] = {}
        for src, ds in rw.datasets(root):
            if (src, ds) not in META:   # exchange reference files (series lists) are not quote feeds
                continue
            df = rw.load(root, src, ds)
            self.raw[(src, ds)] = df
            self.cur[(src, ds)] = rw.latest(df)
        self.asof = max(df.as_of_date.max() for df in self.raw.values())
        first = min(df.as_of_date.min() for df in self.raw.values())
        self.cal = Calendars(str(first.date()), str((self.asof + pd.Timedelta(days=7)).date()))
        self.inventory, self.issues = self._checks()
        self.arrivals = self._arrivals()

    # ---------------------------------------------------------------- series access
    def s(self, src, ds, ticker, field=None, tenor=None, strike=None) -> pd.Series:
        d = self.cur[(src, ds)]
        m = d.ticker == ticker
        if field is not None:
            m &= d.field == field
        if tenor is not None:
            m &= d.tenor == tenor
        if strike is not None:
            m &= d.strike == strike
        return d[m].set_index("value_date").value.sort_index()

    def clean(self, s: pd.Series) -> pd.Series:
        """Series with spike-and-revert prints removed for display (they stay in the issue log)."""
        df = pd.DataFrame(dict(value_date=s.index, ticker="x", field="x", tenor="", strike=-1.0, value=s.values))
        bad = rw.outliers(df)
        return s.drop(bad.value_date.values, errors="ignore")

    # ---------------------------------------------------------------- checks
    def _checks(self):
        rows, issues = [], []
        for (src, ds), df in self.raw.items():
            m = META[(src, ds)]
            tag = f"{src}/{ds}"
            cur = self.cur[(src, ds)]
            num = cur[~cur.field.isin(["maturity_yyyymmdd", "issue_yyyymmdd", "coupon_freq", "coupon"])]
            miss = rw.missing_days(df, self.cal, m.calendar)
            corr = rw.corrections(df)
            listed = ds in EXCHANGE_SETTLEMENTS
            if listed:   # time-series checks on futures only
                opts = set(num.ticker[num.field == "implied_vol"])   # futures have no implied vol
                num = num[~num.ticker.isin(opts)]
            outl = rw.outliers(num) if ds not in ("index_dividends", "bond_reference") else num.iloc[:0]
            check_stale = ds not in ("policy_rate", "policy_rates", "fed_funds_target", "index_dividends", "bond_reference")
            rep = rw.repeats(num) if check_stale else num.iloc[:0].assign(same=False)
            hol = np.zeros(len(rep), bool)
            n_hol = 0
            if m.holiday_mode == "stale" and len(rep):
                lc = local_calendar_for(m, rep).values
                closed = {k: not self.cal.is_open(k[0], k[1].date()) for k in set(zip(lc, rep.value_date))}
                hol = np.array([closed[k] for k in zip(lc, rep.value_date)])
                sel = hol & rep.same.values
                for (d, c), g in rep[sel].assign(_lc=lc[sel]).groupby(["value_date", "_lc"]):
                    n_hol += 1
                    issues.append(dict(date=d, dataset=tag, kind="Holiday republication", series=", ".join(sorted(g.ticker.unique()))[:48],
                                       detail=f"{len(g)} series repeat the prior value; {c} market closed"))
            st = rw.stale(rep, hol)
            for d in miss:
                issues.append(dict(date=d, dataset=tag, kind="Missing delivery", series="", detail="No file arrived for this publication day"))
            for _, r in corr.iterrows():
                lag = (r.corrected_ingested - r.first_ingested).total_seconds() / 86400
                issues.append(dict(date=r.value_date, dataset=tag, kind="Late correction", series=r.ticker,
                                   detail=f"{r.field} {r.tenor} {_strike(r.strike)} first printed {r.first_print:g}, corrected to {r.corrected:g} {lag:.1f} days later".replace("  ", " ")))
            for _, r in outl.iterrows():
                issues.append(dict(date=r.value_date, dataset=tag, kind="Suspected outlier", series=r.ticker,
                                   detail=f"{r.field} {r.tenor} {_strike(r.strike)} jumped {r.prev:g} to {r.value:g} and reverted (robust z {r.score:.0f})".replace("  ", " ")))
            for _, r in st.iterrows():
                issues.append(dict(date=r.value_date, dataset=tag, kind="Stale print", series=r.ticker,
                                   detail=f"{r.field} {r.tenor} {_strike(r.strike)} repeats {r.value:g}".replace("  ", " ")))
            expected = sum(1 for d in pd.bdate_range(df.as_of_date.min(), df.as_of_date.max()) if self.cal.is_open(m.calendar, d.date()))
            rows.append(dict(source=src, dataset=ds, tag=tag, section=section_of(tag), records=len(df), files=df.batch_id.nunique(),
                             first=df.as_of_date.min(), last=df.as_of_date.max(), expected=expected, missing=len(miss),
                             corrections=len(corr), outliers=len(outl), stale=len(st), holiday=n_hol,
                             calendar=m.calendar, tz=m.tz, publish=m.publish_time, lag=m.lag_days))
        iss = pd.DataFrame(issues).sort_values("date", ascending=False).reset_index(drop=True)
        return pd.DataFrame(rows), iss

    def _arrivals(self) -> list[Arrival]:
        out = []
        for (src, ds), df in self.raw.items():
            m = META[(src, ds)]
            first = df[df.batch_id.str.endswith("-001")].groupby("as_of_date").ingested_at.min()
            # hours since local midnight of the publication day, so a 00:20 next-day arrival reads 24.3
            loc = first.dt.tz_convert(LOCAL_TZ).dt.tz_localize(None)
            hours = (loc - first.index.to_series()).dt.total_seconds() / 3600
            due = self.cal.is_open(m.calendar, self.asof.date())
            today = hours.get(self.asof)
            p10, p50, p90 = np.percentile(hours.values, [10, 50, 90])
            if today is not None:
                status = "late" if today > p90 + 0.5 else "on time"
            else:
                status = "missing" if due else "not due"
            out.append(Arrival(f"{src}/{ds}", f"{src} {ds.replace('_', ' ')}", status, today, p10, p50, p90))
        return sorted(out, key=lambda a: a.p50_h)

    def recent_issue_counts(self, days=30) -> dict[str, int]:
        cut = self.asof - pd.Timedelta(days=days)
        rec = self.issues[self.issues.date > cut]
        return rec.dataset.map(section_of).value_counts().to_dict()
