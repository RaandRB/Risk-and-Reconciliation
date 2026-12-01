"""Latent 'true world' simulation.

Everything the mock vendors quote is a deterministic function of this state:
equity spot + 2-factor Bergomi variance (+ jumps), implied vol surfaces (ATM level from the variance,
smile shape from real SPX smiles, see smiles.py),
policy rates / overnight rates / Nelson-Siegel OIS curves / swap spreads / IBOR basis,
FX spot and government bond prices. The state is saved to data/_generator_truth/.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from randr.conventions.instruments import BondTerms, bond_flows

from .smiles import SmileShapes

DT = 1.0 / 252.0
CCYS = ["SEK", "EUR", "USD"]
INDICES = {"SX5E": "EUR", "SPX": "USD", "OMXS30": "SEK"}
INDEX_CAL = {"SX5E": "TARGET", "SPX": "US", "OMXS30": "SE"}
CCY_CAL = {"SEK": "SE", "EUR": "TARGET", "USD": "US"}

# Monetary policy meetings: (months, weekday 0=Mon, nth occurrence (-1 = last), days to effective date)
MEETINGS = {
    "SEK": dict(months=[2, 3, 5, 6, 8, 9, 11, 12], weekday=2, nth=4, effective_lag=7),
    "EUR": dict(months=[1, 3, 4, 6, 7, 9, 10, 12], weekday=3, nth=3, effective_lag=6),
    "USD": dict(months=[1, 3, 5, 6, 7, 9, 10, 12], weekday=2, nth=-1, effective_lag=1),
}

# Effective lower bound on the policy rate. The Fed has never set a target range below 0-0.25%, so the USD rate
# (the middle of the range) stops at 0.125%. The Riksbank and ECB did go negative (-0.50%), so SEK and EUR are free.
POLICY_FLOOR = {"USD": 0.00125}

# Synthetic government bonds (invented issues; ISIN-like codes are marked SYN).
BONDS = [
    # id, ccy, coupon %, maturity, issue date
    ("SGB 1058", "SEK", 2.50, "2025-05-12", "2013-01-15"),
    ("SGB 1059", "SEK", 1.00, "2026-11-12", "2015-01-20"),
    ("SGB 1060", "SEK", 0.75, "2028-05-12", "2016-03-08"),
    ("SGB 1061", "SEK", 0.75, "2029-11-12", "2017-05-16"),
    ("SGB 1062", "SEK", 0.125, "2031-05-12", "2020-02-11"),
    ("SGB 1064", "SEK", 1.75, "2033-11-11", "2023-03-01"),
    ("SGB 1063", "SEK", 0.50, "2045-11-24", "2021-03-02"),
    ("DBR 0 08/26", "EUR", 0.00, "2026-08-15", "2016-06-14"),
    ("DBR 0.5 02/27", "EUR", 0.50, "2027-02-15", "2017-01-10"),
    ("DBR 0.25 02/29", "EUR", 0.25, "2029-02-15", "2019-01-08"),
    ("DBR 0 02/31", "EUR", 0.00, "2031-02-15", "2021-01-12"),
    ("DBR 1.7 08/32", "EUR", 1.70, "2032-08-15", "2022-06-21"),
    ("DBR 2.6 08/34", "EUR", 2.60, "2034-08-15", "2024-04-09"),
    ("DBR 1.25 08/48", "EUR", 1.25, "2048-08-15", "2017-09-05"),
]

VOL_TENORS = {"1W": 7 / 365, "1M": 1 / 12, "2M": 2 / 12, "3M": 0.25, "6M": 0.5, "9M": 0.75,
              "1Y": 1.0, "18M": 1.5, "2Y": 2.0}
MONEYNESS = [60, 70, 75, 80, 85, 90, 95, 97.5, 100, 102.5, 105, 110, 115, 120, 130, 140]


def _ou_step(x, kappa, vol, z):
    a = np.exp(-kappa * DT)
    return x * a + vol * np.sqrt((1 - a * a) / (2 * kappa)) * z


class TruthCurve:
    """One day's true curve as an object with .zero(t) and .df(t), t in curve time (ACT/365F from the day).
    OIS: Nelson-Siegel; govt: OIS minus the spread nodes; the shape the curve fit is checked against."""

    def __init__(self, b0, b1, b2, lam, spread=None):
        self.p, self.spread = (b0, b1, b2, lam), spread

    def zero(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        z = ns_zero(t, *self.p)
        return z - self.spread(t) if self.spread is not None else z

    def df(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        return np.exp(-self.zero(t) * t)


def ns_zero(tau, b0, b1, b2, lam):
    """Nelson-Siegel continuously compounded zero rate; arrays broadcast (dates x tenors)."""
    tau = np.maximum(np.asarray(tau, float), 1e-6)
    x = tau / lam
    load = (1 - np.exp(-x)) / x
    return b0 + b1 * load + b2 * (load - np.exp(-x))


def interp_nodes(tau, node_tenors, node_values):
    """Flat-extrapolated linear interpolation of per-date node values (dates x nodes) at tenors."""
    tau = np.atleast_1d(np.asarray(tau, float))
    out = np.empty(node_values.shape[:-1] + tau.shape)
    for j, t in enumerate(tau):
        t = min(max(t, node_tenors[0]), node_tenors[-1])
        i = np.searchsorted(node_tenors, t, side="right") - 1
        i = min(i, len(node_tenors) - 2)
        w = (t - node_tenors[i]) / (node_tenors[i + 1] - node_tenors[i])
        out[..., j] = (1 - w) * node_values[..., i] + w * node_values[..., i + 1]
    return out


@dataclass
class World:
    dates: pd.DatetimeIndex
    params: dict
    equity: dict = field(default_factory=dict)       # index -> DataFrame(spot, var, x1, x2, div_points, jump)
    eq_const: dict = field(default_factory=dict)     # Bergomi constants per index
    stress: np.ndarray | None = None
    vol: dict = field(default_factory=dict)          # index -> dict(theta (n x tenors) ATM total variance, tenors)
    shapes: SmileShapes | None = None                # real smile shapes, one per day
    rates: dict = field(default_factory=dict)        # ccy -> DataFrame
    meetings: dict = field(default_factory=dict)     # ccy -> DataFrame(announce, effective, change)
    spread_nodes: dict = field(default_factory=dict)  # ccy -> (tenors, n x k array)
    basis_nodes: dict = field(default_factory=dict)   # ccy -> (tenors, n x k array)
    fx: pd.DataFrame | None = None
    bonds: pd.DataFrame | None = None                # long: date, bond, clean, dirty, accrued, ytm
    implied_divs: pd.DataFrame | None = None

    # ---- curve helpers -------------------------------------------------------------
    def ois_zero(self, ccy, tau):
        r = self.rates[ccy]
        return ns_zero(np.asarray(tau)[None, :], r.b0.values[:, None], r.b1.values[:, None],
                       r.b2.values[:, None], self.params["rates"]["ccy"][ccy]["ns_lambda"])

    def ois_curve(self, ccy, i) -> TruthCurve:
        r = self.rates[ccy].iloc[i]
        return TruthCurve(r.b0, r.b1, r.b2, self.params["rates"]["ccy"][ccy]["ns_lambda"])

    def govt_curve(self, ccy, i) -> TruthCurve:
        tn, nodes = self.spread_nodes[ccy]
        c = self.ois_curve(ccy, i)
        c.spread = lambda t: interp_nodes(t, tn, nodes[i:i + 1])[0] / 1e4
        return c

    def basis_at(self, ccy, i, t):
        tn, nodes = self.basis_nodes[ccy]
        return interp_nodes(t, tn, nodes[i:i + 1])[0] / 1e4

    def govt_zero(self, ccy, tau):
        tn, nodes = self.spread_nodes[ccy]
        return self.ois_zero(ccy, tau) - interp_nodes(tau, tn, nodes) / 1e4

    def ibor_basis(self, ccy, tau):
        tn, nodes = self.basis_nodes[ccy]
        return interp_nodes(tau, tn, nodes) / 1e4

    def fwd_variance(self, index, tau):
        """Bergomi forward variance xi_t(t + tau), dates x tenors."""
        c = self.eq_const[index]
        e = self.equity[index]
        tau = np.asarray(tau, float)[None, :]
        x1, x2 = e.x1.values[:, None], e.x2.values[:, None]
        k1, k2, th, al, nu = c["k1"], c["k2"], c["theta"], c["alpha"], c["nu"]
        expo = nu * al * ((1 - th) * np.exp(-k1 * tau) * x1 + th * np.exp(-k2 * tau) * x2)
        var = ((1 - th) ** 2 * np.exp(-2 * k1 * tau) * c["V11"] + th ** 2 * np.exp(-2 * k2 * tau) * c["V22"]
               + 2 * th * (1 - th) * np.exp(-(k1 + k2) * tau) * c["V12"])
        return c["xi0"] * np.exp(expo - 0.5 * nu ** 2 * al ** 2 * var)


def _meeting_dates(ccy, dates, cal):
    spec = MEETINGS[ccy]
    out = []
    for y in range(dates[0].year, dates[-1].year + 1):
        for m in spec["months"]:
            days = [dt.date(y, m, d) for d in range(1, 32) if _valid(y, m, d)]
            cands = [d for d in days if d.weekday() == spec["weekday"]]
            d = cands[spec["nth"] - 1] if spec["nth"] > 0 else cands[-1]
            while not cal.is_open(CCY_CAL[ccy], d):
                d += dt.timedelta(days=1)
            eff = d + dt.timedelta(days=spec["effective_lag"])
            while not cal.is_open(CCY_CAL[ccy], eff):
                eff += dt.timedelta(days=1)
            if dates[0].date() < d <= dates[-1].date():
                out.append((pd.Timestamp(d), pd.Timestamp(eff)))
    return out


def _valid(y, m, d):
    try:
        dt.date(y, m, d)
        return True
    except ValueError:
        return False


def simulate(p: dict, cal, rng: np.random.Generator) -> World:
    dates = pd.bdate_range(p["start"], p["end"])
    n = len(dates)
    w = World(dates=dates, params=p)
    names = list(INDICES)
    m = len(names)

    # ------------------------------------------------------------------ equity
    e = p["equity"]
    k1, k2, th, r12, rsv, cs = e["k1"], e["k2"], e["theta"], e["rho12"], e["rho_sv"], e["common_share"]
    alpha = 1 / np.sqrt((1 - th) ** 2 + th ** 2 + 2 * r12 * th * (1 - th))
    V11, V22, V12 = 1 / (2 * k1), 1 / (2 * k2), r12 / (k1 + k2)
    Vs = (1 - th) ** 2 * V11 + th ** 2 * V22 + 2 * th * (1 - th) * V12
    nus = np.array([e["indices"][i]["nu"] for i in names])
    med_var = np.array([e["indices"][i]["median_vol"] ** 2 for i in names])
    xi0 = med_var * np.exp(0.5 * nus ** 2 * alpha ** 2 * Vs)
    for i, nm in enumerate(names):
        w.eq_const[nm] = dict(k1=k1, k2=k2, theta=th, rho12=r12, alpha=alpha, nu=nus[i], xi0=xi0[i],
                              V11=V11, V22=V22, V12=V12, median_var=med_var[i])

    L2 = np.linalg.cholesky(np.array([[1, r12], [r12, 1]]))
    Zc = rng.standard_normal((n, 2)) @ L2.T
    Zi = rng.standard_normal((n, m, 2)) @ L2.T
    Z = np.sqrt(cs) * Zc[:, None, :] + np.sqrt(1 - cs) * Zi
    eps = rng.standard_normal((n, m))
    cov0 = np.array([[V11, V12], [V12, V22]])
    X = rng.multivariate_normal([0, 0], cov0, size=m)  # stationary start, per index
    S = np.array([e["indices"][i]["start"] for i in names])
    q = np.array([e["indices"][i]["div_yield"] for i in names])
    mu = np.array([e["indices"][i]["erp"] for i in names]) + 0.02
    jscale = rng.uniform(0.7, 1.3, size=m)
    kbar = np.exp(e["jump_mean"] + 0.5 * e["jump_std"] ** 2) - 1

    spot = np.empty((n, m)); var = np.empty((n, m)); xs = np.empty((n, m, 2))
    divs = np.zeros((n, m)); jumps = np.zeros((n, m)); stress = np.empty(n); zs_avg = np.empty(n)
    jump_total = np.zeros(n)
    for t in range(n):
        v = xi0 * np.exp(nus * alpha * ((1 - th) * X[:, 0] + th * X[:, 1]) - 0.5 * nus ** 2 * alpha ** 2 * Vs)
        rel = float(np.mean(v / med_var))
        stress[t] = np.clip(np.log(max(rel, 1e-9)) / np.log(2.5), 0, 1)
        spot[t], var[t], xs[t] = S, v, X
        if t == n - 1:
            break
        c = e["corr_calm"] + (e["corr_stress"] - e["corr_calm"]) * stress[t]
        C = np.full((m, m), c); np.fill_diagonal(C, 1.0)
        zv = alpha * ((1 - th) * Z[t, :, 0] + th * Z[t, :, 1])
        zs = rsv * zv + np.sqrt(1 - rsv ** 2) * (np.linalg.cholesky(C) @ eps[t])
        zs_avg[t + 1] = zs.mean()
        lam = e["jump_intensity"] * min(rel, 4.0) ** 1.5  # self-exciting, capped
        nj = rng.poisson(lam * DT)
        J = np.zeros(m)
        if nj > 0:
            Jc = rng.normal(e["jump_mean"], e["jump_std"], size=nj).sum()
            J = Jc * jscale * rng.uniform(0.85, 1.15, size=m)
            jump_total[t + 1] = Jc
        ret = (mu - 0.5 * v - lam * kbar) * DT + np.sqrt(v * DT) * zs + J
        S_cum = S * np.exp(ret)
        D = S_cum * (1 - np.exp(-q * DT))  # continuous dividend yield: the index gives up q*dt of its value every day
        S = S_cum - D
        divs[t + 1], jumps[t + 1] = D, J
        X = np.stack([_ou_step(X[:, 0], k1, 1.0, Z[t, :, 0]), _ou_step(X[:, 1], k2, 1.0, Z[t, :, 1])], axis=1)
        X[:, 0] += e["jump_vol_kick"] * np.abs(J) / (nus * alpha * (1 - th))
    for i, nm in enumerate(names):
        w.equity[nm] = pd.DataFrame(dict(spot=spot[:, i], var=var[:, i], x1=xs[:, i, 0], x2=xs[:, i, 1],
                                         div_points=divs[:, i], jump=jumps[:, i]), index=dates)
    w.stress = stress

    # ------------------------------------------------------------------ rates
    r = p["rates"]
    def corr3(c):
        M = np.full((3, 3), c); np.fill_diagonal(M, 1.0)
        return np.linalg.cholesky(M)
    zm = rng.standard_normal((n, 3)) @ corr3(r["macro_corr"]).T
    zl = rng.standard_normal((n, 3)) @ corr3(r["curve_corr"]).T
    zc = rng.standard_normal((n, 3))
    macro = np.zeros((n, 3)); lvl = np.zeros((n, 3)); curv = np.zeros((n, 3))
    for t in range(1, n):
        macro[t] = _ou_step(macro[t - 1], r["macro_kappa"], r["macro_vol"], zm[t])
        lvl[t] = _ou_step(lvl[t - 1], r["long_kappa"], r["long_vol"], zl[t])
        curv[t] = _ou_step(curv[t - 1], 1.0, 0.006, zc[t])
    # central banks and long rates react to persistent stress, not daily vol spikes
    slow_stress = pd.Series(stress).ewm(halflife=40).mean().values
    for j, ccy in enumerate(CCYS):
        cp = r["ccy"][ccy]
        neutral = cp["neutral"] + macro[:, j] - r["stress_cut"] * slow_stress
        meets = _meeting_dates(ccy, dates, cal)
        policy = np.full(n, cp["policy0"])
        rows = []
        cur = cp["policy0"]
        pending = {}
        for ann, eff in meets:
            ia = dates.get_indexer([ann])[0]
            gap = neutral[ia] - (cur + sum(pending.values()))
            a = abs(gap)
            # inertia: reversing the last move within ~3 meetings needs a much larger gap
            recent = [rw["change"] for rw in rows[-3:] if rw["change"] != 0]
            reversal = bool(recent) and np.sign(recent[-1]) != np.sign(gap)
            hurdle = 0.0075 if reversal else 0.0030
            prob = 1 / (1 + np.exp(-(a - hurdle) / 0.0008))
            step = 0.0
            if a > 0.00125 and rng.uniform() < prob:
                step = 0.0075 if a > 0.02 else 0.005 if a > 0.01 else 0.0025
                step *= np.sign(gap)
            if ccy in POLICY_FLOOR:  # a cut cannot take the rate below the floor
                step = max(step, POLICY_FLOOR[ccy] - (cur + sum(pending.values())))
            pending[eff] = step
            cur_after = cur + sum(pending.values())
            rows.append(dict(announce=ann, effective=eff, change=step, rate_after=cur_after))
            cur, pending = cur_after, {}
        policy = np.full(n, cp["policy0"])
        for row in rows:
            policy[dates >= row["effective"]] = row["rate_after"]
        w.meetings[ccy] = pd.DataFrame(rows)
        on_noise = np.zeros(n)
        zn = rng.standard_normal(n)
        for t in range(1, n):
            on_noise[t] = 0.6 * on_noise[t - 1] + 0.00008 * zn[t]
        on_rate = policy + cp["on_spread"] + on_noise
        if ccy == "USD":
            me = (dates + pd.offsets.BDay(1)).month != dates.month
            qe = me & np.isin(dates.month, [3, 6, 9, 12])
            on_rate = on_rate + me * r["sofr_month_end_bp"] / 1e4 * rng.uniform(0.5, 1.5, n) \
                + qe * r["sofr_quarter_end_bp"] / 1e4 * rng.uniform(0.5, 1.5, n)
        b0 = cp["neutral"] + 0.6 * (neutral - cp["neutral"]) + cp["term_premium"] + lvl[:, j]
        b1 = (policy + cp["on_spread"]) - b0
        b2 = curv[:, j]
        w.rates[ccy] = pd.DataFrame(dict(policy=policy, neutral=neutral, on_rate=on_rate,
                                         b0=b0, b1=b1, b2=b2), index=dates)
        # swap spreads (OIS - govt) and IBOR basis nodes: base + OU noise + stress widening
        sp = r["swap_spread_bp"][ccy]
        tn = np.array(sorted(float(k) for k in sp))
        base = np.array([sp[k] for k in sorted(sp, key=float)])
        noise = np.zeros((n, len(tn))); zz = rng.standard_normal((n, len(tn)))
        for t in range(1, n):
            noise[t] = _ou_step(noise[t - 1], 2.0, 4.0, zz[t])
        w.spread_nodes[ccy] = (tn, base[None, :] + noise + 8.0 * stress[:, None])
        if ccy in r["ibor_basis_bp"]:
            bs = r["ibor_basis_bp"][ccy]
            tn = np.array(sorted(float(k) for k in bs))
            base = np.array([bs[k] for k in sorted(bs, key=float)])
            noise = np.zeros((n, len(tn))); zz = rng.standard_normal((n, len(tn)))
            for t in range(1, n):
                noise[t] = _ou_step(noise[t - 1], 3.0, 3.0, zz[t])
            mult = 1 + (r["basis_stress_mult"] - 1) * stress
            w.basis_nodes[ccy] = (tn, np.maximum(base[None, :] * mult[:, None] + noise, 1.0))

    # ------------------------------------------------------------------ vol surfaces (ATM level + real smile shape)
    vs = p["vol_surface"]
    taus = np.array(list(VOL_TENORS.values()))
    ugrid = np.linspace(0, taus.max(), 400)
    for nm in names:
        xi = w.fwd_variance(nm, ugrid)  # n x u
        cum = np.concatenate([np.zeros((n, 1)), np.cumsum(0.5 * (xi[:, 1:] + xi[:, :-1]) * np.diff(ugrid), axis=1)], axis=1)
        theta = np.stack([np.interp(taus, ugrid, cum[t]) for t in range(n)]) * vs["vrp"]
        w.vol[nm] = dict(theta=theta, tenors=list(VOL_TENORS))
        rng.standard_normal(n)  # the retired SSVI skew jitter: still drawn so FX, bonds and quirks keep their seeded path
    w.shapes = SmileShapes(n)

    # ------------------------------------------------------------------ FX
    f = p["fx"]
    rel = np.exp(stress * np.log(2.5))
    fxv = {}
    for pair, jb in (("EURSEK", f["jump_beta_sek"]), ("EURUSD", -0.25)):
        fp = f[pair]
        sig = fp["vol"] * rel ** f["vol_beta"]
        c = fp["corr_equity"]
        z = c * zs_avg / max(np.std(zs_avg[1:]), 1e-9) + np.sqrt(1 - c * c) * rng.standard_normal(n)
        shock = sig * np.sqrt(DT) * z - jb * jump_total
        x = np.zeros(n)  # log deviation from the starting level, weakly mean reverting
        for t in range(1, n):
            x[t] = x[t - 1] * np.exp(-0.35 * DT) + shock[t]
        fxv[pair] = fp["start"] * np.exp(x)
    w.fx = pd.DataFrame(fxv, index=dates)
    w.fx["USDSEK"] = w.fx.EURSEK / w.fx.EURUSD

    # ------------------------------------------------------------------ bonds
    w.bonds = _bond_prices(w, rng)

    # ------------------------------------------------------------------ implied dividends (annual points)
    rows = []
    zd = rng.standard_normal((n, m))
    dn = np.zeros((n, m))
    for t in range(1, n):
        dn[t] = _ou_step(dn[t - 1], 1.0, 0.10, zd[t])
    for i, nm in enumerate(names):
        for h in range(3):
            yrs = dates.year + h
            rows.append(pd.DataFrame(dict(date=dates, index=nm, year=yrs,
                                          points=spot[:, i] * q[i] * np.exp(dn[:, i] + 0.03 * h))))
    w.implied_divs = pd.concat(rows, ignore_index=True)
    return w


def _bond_prices(w: World, rng) -> pd.DataFrame:
    out = []
    dates = w.dates
    for bid, ccy, cpn, mat, iss in BONDS:
        mat, iss = pd.Timestamp(mat), pd.Timestamp(iss)
        live = (dates >= iss) & (dates < mat)
        if not live.any():
            continue
        d = dates[live]
        terms = BondTerms(cpn, mat.date(), ccy, issue=iss.date())   # conventions (A7): ACT/ACT ICMA, short front stub
        rich = np.zeros(len(d)); z = rng.standard_normal(len(d))
        for t in range(1, len(d)):
            rich[t] = _ou_step(rich[t - 1], 4.0, 0.0010, z[t])
        idx = np.where(live)[0]
        clean = np.empty(len(d)); acc = np.empty(len(d)); dirty = np.empty(len(d))
        for k, (t, day) in enumerate(zip(idx, d)):
            f = bond_flows(terms, day.date())
            df = w.govt_curve(ccy, t).df(f.t) * np.exp(-rich[k] * f.t)
            dirty[k] = (f.amount * df).sum()
            acc[k] = f.accrued
            clean[k] = dirty[k] - acc[k]
        out.append(pd.DataFrame(dict(date=d, bond=bid, ccy=ccy, coupon=cpn, maturity=mat,
                                     clean=clean, accrued=acc, dirty=dirty)))
    return pd.concat(out, ignore_index=True)


def smile_vol(w: World, days, theta, k, T):
    """True implied vol on each day: days (n,) day indices, theta (n,) ATM total variance at expiry T (n,),
    k (n, m) log forward-moneyness -> (n, m)."""
    return np.stack([w.shapes.vol(int(i), float(th), float(t), kk) for i, th, t, kk in zip(days, theta, T, k)])
