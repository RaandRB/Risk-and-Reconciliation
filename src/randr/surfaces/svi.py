"""SVI-JW per expiry (the production fit, decision S1), controlled extrapolation in k and T, Durrleman g(k),
normalised Black prices on a forward of 1, and arbitrage checks on the raw quotes."""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm


# ------------------------------------------------------------------ SVI-JW
def svi_raw(k, a, b, rho, m, sig):
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sig ** 2))


def jw_to_raw(t, v, psi, p, c, vt):
    """Gatheral and Jacquier (2014), Lemma 3.2: SVI-JW (v, psi, p, c, v~) at expiry t to raw (a, b, rho, m, sigma)."""
    w = v * t
    sw = np.sqrt(w)
    b = sw * (c + p) / 2
    rho = 1 - p * sw / b
    beta = rho - 2 * psi * sw / b
    alpha = np.sign(beta) * np.sqrt(1 / beta ** 2 - 1)
    m = (v - vt) * t / (b * (-rho + np.sign(alpha) * np.sqrt(1 + alpha ** 2) - alpha * np.sqrt(1 - rho ** 2)))
    sig = alpha * m
    a = vt * t - b * sig * np.sqrt(1 - rho ** 2)
    return a, b, rho, m, sig


def raw_to_jw(t, a, b, rho, m, sig):
    w = a + b * (-rho * m + np.sqrt(m ** 2 + sig ** 2))
    sw = np.sqrt(w)
    return (w / t, b / (2 * sw) * (-m / np.sqrt(m ** 2 + sig ** 2) + rho), b * (1 - rho) / sw, b * (1 + rho) / sw,
            (a + b * sig * np.sqrt(1 - rho ** 2)) / t)


def svi_g(k, a, b, rho, m, sig):
    """Durrleman's g(k); g >= 0 everywhere means no butterfly arbitrage in the slice."""
    x = k - m
    r = np.sqrt(x ** 2 + sig ** 2)
    w, w1, w2 = a + b * (rho * x + r), b * (rho + x / r), b * sig ** 2 / r ** 3
    return (1 - k * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2


KCAL = np.linspace(-1.5, 1.0, 251)


def fit_svi_jw(grid, x0=None):
    """grid: columns T, k, iv. One free SVI-JW slice per expiry, least squares in vol, nothing tying slices together.
    Coordinates (v, u, p, c, r): psi = -p/2 + u (c + p)/2 and v~ = r v. The bounds only keep the map back to raw SVI defined."""
    Ts = np.sort(grid["T"].unique())
    out = dict(T=Ts, raw=[], jw=[], x=[], rmse_slice=[], kq=[])
    sq = []
    for j, t in enumerate(Ts):
        gg = grid[np.isclose(grid["T"], t)]
        k, iv = gg.k.values, gg.iv.values
        to_raw = lambda x: jw_to_raw(t, x[0], -x[2] / 2 + x[1] * (x[2] + x[3]) / 2, x[2], x[3], x[4] * x[0])
        res = lambda x: np.sqrt(np.maximum(svi_raw(k, *to_raw(x)), 1e-12) / t) - iv
        atm = iv[np.argmin(np.abs(k))]
        starts = [x0[j]] if x0 is not None else []
        starts += [np.array([atm ** 2, 0.3, 1.0, 0.3, 0.8]), np.array([atm ** 2, 0.15, 2.0, 0.5, 0.6])]
        best = None
        for s0 in starts:
            sol = least_squares(res, np.clip(s0, [1e-4, 1e-3, 1e-4, 1e-4, 1e-3], [9.0, 0.999, 50.0, 50.0, 0.999]),
                                bounds=([1e-5, 1e-4, 1e-5, 1e-5, 1e-4], [10.0, 0.9999, 100.0, 100.0, 0.9999]), xtol=1e-12, ftol=1e-12)
            if best is None or sol.cost < best.cost:
                best = sol
            if x0 is not None and np.sqrt(2 * best.cost / len(k)) < 3e-3:
                break
        x = best.x
        raw = to_raw(x)
        out["x"].append(x); out["raw"].append(raw); out["jw"].append(raw_to_jw(t, *raw)); out["kq"].append((float(k.min()), float(k.max())))
        r = res(x)
        sq.append(r ** 2); out["rmse_slice"].append(float(np.sqrt(np.mean(r ** 2)) * 1e4))
    out["rmse_bp"] = float(np.sqrt(np.mean(np.concatenate(sq))) * 1e4)
    # checks on the raw slices, inside the quoted strikes: density, and slices crossing (calendar) where both are quoted
    out["g_min"] = float(min(svi_g(np.linspace(*q, 101), *r).min() for r, q in zip(out["raw"], out["kq"])))
    gaps = []
    for j in range(len(Ts) - 1):
        kk = np.linspace(max(out["kq"][j][0], out["kq"][j + 1][0]), min(out["kq"][j][1], out["kq"][j + 1][1]), 101)
        gaps.append(float((svi_raw(kk, *out["raw"][j + 1]) - svi_raw(kk, *out["raw"][j])).min()))
    out["cal_gap"] = min(gaps)
    out["n_cross"] = int(sum(gp < -1e-8 for gp in gaps))
    out["calendar_ok"] = out["n_cross"] == 0
    out["wing_max"] = float(max(r[1] * (1 + abs(r[2])) for r in out["raw"]))       # raw SVI asymptotic slope; extrapolation caps it at 2
    return out


def _w_in(fit, j, k):
    """Slice j inside its quoted strikes: the fitted SVI."""
    return svi_raw(k, *fit["raw"][j])


EDGE_FRAC = 0.25     # the outer share of the quoted k-range whose secant slope limits the extrapolation slope


def svi_slice(fit, j, k):
    """Slice j read with controlled extrapolation in k: SVI inside the quoted strikes; outside, straight on in total variance from the
    last quoted strike, with the slope at that strike limited two ways: to Lee's [-2, 0] on the put side and [0, 2] on the call side, and to
    the secant slope over the outer EDGE_FRAC of the quoted range when that is flatter. The local slope of an SVI that chases one stray
    last quote can be many times its neighbourhood's (SX5E, 12 Nov 2025: the 2Y wing read 24% against 14.6% the days either side, and
    the history of that jump made scenario surfaces no pricer could use); the secant does not follow a single quote."""
    k0, k1 = fit["kq"][j]
    k = np.asarray(k, float)
    h = 1e-5
    sl = lambda kx: (_w_in(fit, j, kx + h) - _w_in(fit, j, kx - h)) / (2 * h)
    d = EDGE_FRAC * (k1 - k0)
    sec_lo = (_w_in(fit, j, k0 + d) - _w_in(fit, j, k0)) / d
    sec_hi = (_w_in(fit, j, k1) - _w_in(fit, j, k1 - d)) / d
    w = _w_in(fit, j, np.clip(k, k0, k1))
    w = np.where(k < k0, w + np.clip(max(sl(k0), sec_lo), -2, 0) * (k - k0), w)
    w = np.where(k > k1, w + np.clip(min(sl(k1), sec_hi), 0, 2) * (k - k1), w)
    return w


def svi_w(fit, k, T):
    """Total variance at any (k, T). In k: svi_slice. In T, at fixed k: join_T."""
    return join_T(fit["T"], lambda j, k: svi_slice(fit, j, k), k, T)


def join_T(Ts, slice_w, k, T):
    """Total variance at (k, T) from slices j = 0.. at expiries Ts, slice_w(j, k) being slice j's total variance. In T, at fixed k:
    each slice is first lifted to the running maximum of the slices before it (no calendar arbitrage between slices), then linear
    in total variance between slices (so the T-derivative is piecewise constant and jumps at each expiry), proportional to T before
    the first slice, and the last forward variance (floored at 0) carried on after the last."""
    k, T = np.broadcast_arrays(np.asarray(k, float), np.asarray(T, float))
    Wk = np.maximum.accumulate(np.array([slice_w(j, k) for j in range(len(Ts))]), axis=0)
    out = np.empty(k.shape)
    lo = T <= Ts[0]
    hi = T >= Ts[-1]
    mid = ~lo & ~hi
    out[lo] = (Wk[0] * T / Ts[0])[lo]
    slope = (Wk[-1] - Wk[-2]) / (Ts[-1] - Ts[-2])
    out[hi] = (Wk[-1] + np.maximum(slope, 0) * (T - Ts[-1]))[hi]
    j = np.clip(np.searchsorted(Ts, T) - 1, 0, len(Ts) - 2)
    a = (T - Ts[j]) / (Ts[j + 1] - Ts[j])
    ii = np.indices(k.shape)
    w_int = (1 - a) * Wk[(j,) + tuple(ii)] + a * Wk[(j + 1,) + tuple(ii)]
    out[mid] = w_int[mid]
    return out


def slice_g(fit, j, k, h=1e-4):
    """Durrleman's g(k) of the slice as read, by finite differences."""
    w, wp, wm = svi_slice(fit, j, k), svi_slice(fit, j, k + h), svi_slice(fit, j, k - h)
    w1, w2 = (wp - wm) / (2 * h), (wp - 2 * w + wm) / h ** 2
    return (1 - k * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2


def density_slice(fit, j, k):
    w = svi_slice(fit, j, k)
    dm = -k / np.sqrt(w) - np.sqrt(w) / 2
    return slice_g(fit, j, k) / np.sqrt(2 * np.pi * w) * np.exp(-dm ** 2 / 2)


def w_from_call(k, c):
    """Total variance from an undiscounted call on a forward of 1 (bisection, vectorised)."""
    lo, hi = np.full(np.shape(k), 1e-10), np.full(np.shape(k), 25.0)
    for _ in range(80):
        m = 0.5 * (lo + hi)
        up = call_n(k, m) < c
        lo, hi = np.where(up, m, lo), np.where(up, hi, m)
    return 0.5 * (lo + hi)


def quote_arb(grid):
    """Arbitrage in the quotes themselves: (calendar, butterfly). Calendar: a quote's total variance above the next expiry's, read linearly
    between that expiry's quotes at the same k. Butterfly: quoted call prices (forward units) not convex in strike."""
    from scipy.stats import norm
    Ts = np.sort(grid["T"].unique())
    sl = [grid[np.isclose(grid["T"], t)].sort_values("k") for t in Ts]
    cal = conv = False
    for j, (t, a) in enumerate(zip(Ts, sl)):
        k, w = a.k.values, a.iv.values ** 2 * t
        if j + 1 < len(Ts):
            b = sl[j + 1]
            inr = (k >= b.k.min()) & (k <= b.k.max())
            cal |= bool((inr & (np.interp(k, b.k.values, b.iv.values ** 2 * Ts[j + 1]) < w)).any())
        d1 = -k / np.sqrt(w) + np.sqrt(w) / 2
        c = norm.cdf(d1) - np.exp(k) * norm.cdf(d1 - np.sqrt(w))
        conv |= bool((np.diff(np.diff(c) / np.diff(np.exp(k))) < -1e-12).any())
    return cal, conv


def otm_n(k, w):
    """Undiscounted out-of-the-money option on a forward of 1 (put for k < 0, call otherwise): accurate when tiny."""
    sw = np.sqrt(w)
    d1 = -k / sw + sw / 2
    return np.where(k < 0, np.exp(k) * norm.cdf(-(d1 - sw)) - norm.cdf(-d1), norm.cdf(d1) - np.exp(k) * norm.cdf(d1 - sw))


def call_n(k, w):
    """Undiscounted call on a forward of 1, strike e^k, total variance w."""
    sw = np.sqrt(w)
    d1 = -k / sw + sw / 2
    return norm.cdf(d1) - np.exp(k) * norm.cdf(d1 - sw)
