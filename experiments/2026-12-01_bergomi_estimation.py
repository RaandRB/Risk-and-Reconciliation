"""Can the 2-factor Bergomi parameters be recovered from the history of the ATM term structure? Feeds card P3.

Method: daily log changes of ATM forward variance per tenor bucket, (theta_j - theta_{j-1}) / (T_j - T_{j-1}), at constant
tenor. Under Bergomi their covariance across buckets is
  C_ij = nu^2 a^2 dt [ (1-th)^2 L_i(k1) L_j(k1) + th^2 L_i(k2) L_j(k2) + th (1-th) rho12 (L_i(k1) L_j(k2) + L_i(k2) L_j(k1)) ],
L_j(k) the bucket average of exp(-k tau). Fit (nu, k1, k2, th, rho12) to the off-diagonal entries (the diagonal carries
the quote noise). Spot-vol correlation from returns against the shortest bucket. Run on the generator's noise-free ATM
theta (control) and on the vendor ATM vols at moneyness 1.0 (what V1 has), over the whole history, 1000 and 250 days.

Result (2026-12-01, SX5E): on noise-free theta, k1 9.52 and k2 0.403 recovered (true 9.54, 0.403), nu 1.26-1.33 vs 1.12
(likely the jump vol-kick), rho_sv -0.77 vs -0.72. On vendor ATM quotes the shape is not identified (k2, rho12 at bounds);
nu alone with the shape fixed is 1.19 (1000d) / 1.28 (250d). Vol swap convexity at 1Y: 0.16 vp (true nu) to 0.23 vp (1.33).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

DT = 1 / 252
TRUE = dict(nu=1.1194, k1=9.537, k2=0.4028, th=0.2841, rho12=0.2079, rho_sv=-0.7155)
TEN = {"1W": 0.019178, "1M": 1 / 12, "2M": 1 / 6, "3M": 0.25, "6M": 0.5, "9M": 0.75, "1Y": 1.0, "18M": 1.5, "2Y": 2.0}


def loads(k, T):
    T0 = np.r_[0.0, T[:-1]]
    return (np.exp(-k * T0) - np.exp(-k * T)) / (k * (T - T0))


def model_cov(p, T):
    nu, k1, k2, th, r = p
    a2 = 1 / ((1 - th) ** 2 + th ** 2 + 2 * r * th * (1 - th))
    L1, L2 = loads(k1, T), loads(k2, T)
    return nu ** 2 * a2 * DT * ((1 - th) ** 2 * np.outer(L1, L1) + th ** 2 * np.outer(L2, L2)
                                + th * (1 - th) * r * (np.outer(L1, L2) + np.outer(L2, L1)))


def fit(theta, T, ret):
    fv = np.diff(np.c_[np.zeros(len(theta)), theta], axis=1) / np.diff(np.r_[0.0, T])
    d = np.diff(np.log(np.maximum(fv, 1e-8)), axis=0)
    d = d[np.isfinite(d).all(1)]
    C = np.cov(d, rowvar=False)
    iu = np.triu_indices(len(T), 1)
    f = lambda p: (model_cov(p, T) - C)[iu] / C[iu].std()
    best = None
    for k1 in (3.0, 10.0, 30.0):
        for k2 in (0.2, 1.0):
            r = least_squares(f, [1.0, k1, k2, 0.3, 0.2], bounds=([0.05, 1.0, 0.01, 0.01, -0.99], [5, 100, 3.0, 0.99, 0.99]))
            if best is None or r.cost < best.cost:
                best = r
    rr = ret[-len(d):]
    ok = np.isfinite(rr)
    rsv = np.corrcoef(rr[ok], d[ok, 0])[0, 1]
    return dict(zip(["nu", "k1", "k2", "th", "rho12"], best.x)), rsv, len(d)


def main():
    tr = pd.read_parquet("data/_generator_truth/vol_atm.parquet").query("index == 'SX5E'")
    th_true = tr.pivot(index="date", columns="tenor", values="theta")[list(TEN)]
    v = pd.read_parquet("data/canonical/market/vol_surface").query("underlying_id == 'INDEX.SX5E' and moneyness == 1.0")
    iv = v.pivot_table(index="date", columns="tenor", values="implied_vol")[list(TEN)]
    T = np.array(list(TEN.values()))
    th_vend = iv.values ** 2 * T
    sp = pd.read_parquet("data/canonical/market/index_eod.parquet").query("instrument_id == 'INDEX.SX5E'").set_index("date").close
    sp.index = pd.to_datetime(sp.index)
    rows = []
    for name, th, idx in (("truth theta", th_true.values, pd.to_datetime(th_true.index)), ("vendor ATM", th_vend, pd.to_datetime(iv.index))):
        ret_all = np.log(sp.reindex(idx)).diff().values[1:]
        for look in (None, 1000, 250):
            sl = slice(None) if look is None else slice(-look - 1, None)
            p, rsv, n = fit(th[sl], T, ret_all[sl][-(len(th[sl]) - 1):] if look else ret_all)
            rows.append(dict(source=name, days=n, **{k: round(x, 3) for k, x in p.items()}, rho_sv=round(rsv, 3)))
    rows.append(dict(source="generator truth", days=None, **TRUE))
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nvol swap convexity sqrt(K_var) - K_vol, vol points, flat xi0 = 23%^2 (today's 1M ATM), true k1, k2, th, rho12")
    for Tm in (0.5, 1.0, 2.0):
        print(f"  T = {Tm}: " + ", ".join(f"nu {nu}: {convexity(nu, Tm) * 100:.2f}" for nu in (0.8, TRUE['nu'], 1.33, 1.5)))


def convexity(nu, Tm, xi=0.23 ** 2, n=200):
    """Second-order vol swap convexity Var(I) / (8 K^1.5), I the realised variance over [0, Tm] under 2-factor Bergomi."""
    k = np.array([TRUE["k1"], TRUE["k2"]]); th, r = TRUE["th"], TRUE["rho12"]
    w = np.array([1 - th, th]); R = np.array([[1, r], [r, 1]]); a2 = 1 / (w @ R @ w)
    t = (np.arange(n) + 0.5) * Tm / n
    tt, uu = np.minimum.outer(t, t), np.maximum.outer(t, t)
    cov = sum(w[i] * w[j] * R[i, j] * np.exp(-k[j] * (uu - tt)) * (1 - np.exp(-(k[i] + k[j]) * tt)) / (k[i] + k[j])
              for i in range(2) for j in range(2))
    var_I = xi ** 2 * np.mean(np.exp(nu ** 2 * a2 * cov) - 1)
    return var_I / (8 * xi ** 1.5)


if __name__ == "__main__":
    main()
