"""Estimating the 2-factor Bergomi parameters from the history of at-the-money total variance (decision P3). Moved from
experiments/2026-12-01_bergomi_estimation.py, which stays as the study (its result: the shape is identified on noise-free theta, nu to within the
jump vol-kick, and not on raw vendor quotes; this module reads the fitted surface's ATM, svi_jw, instead).

Daily log changes of forward variance per tenor bucket, (theta_j - theta_{j-1}) / (T_j - T_{j-1}), have under Bergomi the covariance
  C_ij = nu^2 alpha^2 dt [ (1-th)^2 L_i(k1) L_j(k1) + th^2 L_i(k2) L_j(k2) + th (1-th) rho12 (L_i(k1) L_j(k2) + L_i(k2) L_j(k1)) ],
L_j(k) the bucket average of exp(-k tau). The off-diagonal entries are fitted (the diagonal carries the quote noise).
 * shape(): (k1, k2, th, rho12) once, with a nu per index, on the covariances of all the indices at once.
 * nu_rho(): nu by least squares on the off-diagonal with the shape fixed (closed form: nu^2 = <M, C> / <M, M>), and rho_sv as the correlation of
   index returns with the change of the shortest bucket.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

DT = 1 / 252
LO = [1.0, 0.01, 0.01, -0.99]
HI = [100.0, 3.0, 0.99, 0.99]


def loads(k, T):
    T0 = np.r_[0.0, T[:-1]]
    return (np.exp(-k * T0) - np.exp(-k * T)) / (k * (T - T0))


def shape_matrix(k1, k2, th, r, T):
    """C / nu^2 per unit of dt, with alpha."""
    a2 = 1 / ((1 - th) ** 2 + th ** 2 + 2 * r * th * (1 - th))
    L1, L2 = loads(k1, T), loads(k2, T)
    return a2 * DT * ((1 - th) ** 2 * np.outer(L1, L1) + th ** 2 * np.outer(L2, L2) + th * (1 - th) * r * (np.outer(L1, L2) + np.outer(L2, L1)))


def fv_changes(theta, T):
    """Daily changes of ln forward variance by bucket, days x buckets; rows with a non-positive forward variance dropped (their index returned)."""
    fv = np.diff(np.c_[np.zeros(len(theta)), theta], axis=1) / np.diff(np.r_[0.0, T])
    ok = (fv > 1e-8).all(1)
    d = np.diff(np.log(np.where(ok[:, None], fv, 1.0)), axis=0)
    keep = ok[1:] & ok[:-1]
    return d[keep], keep


def _cov(theta, T):
    d, _ = fv_changes(theta, T)
    return np.cov(d, rowvar=False)


def shape(thetas: list, T):
    """thetas: one days x buckets array of ATM total variance per index. Returns (dict k1, k2, theta, rho12; list of nu per index)."""
    Cs = [_cov(t, T) for t in thetas]
    iu = np.triu_indices(len(T), 1)
    scale = [C[iu].std() for C in Cs]

    def res(p):
        M = shape_matrix(*p, T)[iu]
        out = []
        for C, s in zip(Cs, scale):
            nu2 = max(M @ C[iu] / (M @ M), 1e-6)                    # the best nu for this shape, per index
            out.append((nu2 * M - C[iu]) / s)
        return np.concatenate(out)

    best = None
    for k1 in (3.0, 10.0, 30.0):
        for k2 in (0.2, 1.0):
            r = least_squares(res, [k1, k2, 0.3, 0.2], bounds=(LO, HI))
            if best is None or r.cost < best.cost:
                best = r
    p = best.x
    M = shape_matrix(*p, T)[iu]
    nus = [float(np.sqrt(max(M @ C[iu] / (M @ M), 1e-6))) for C in Cs]
    return dict(zip(["k1", "k2", "theta", "rho12"], map(float, p))), nus


def nu_rho(theta, T, ret, sh: dict):
    """(nu, rho_sv) on the days given: theta days x buckets, ret the index log returns of the same days (ret[i] from day i-1 to i, ret[0] unused)."""
    d, keep = fv_changes(theta, T)
    C = np.cov(d, rowvar=False)
    iu = np.triu_indices(len(T), 1)
    M = shape_matrix(sh["k1"], sh["k2"], sh["theta"], sh["rho12"], T)[iu]
    nu = float(np.sqrt(max(M @ C[iu] / (M @ M), 1e-6)))
    r = ret[1:][keep]
    ok = np.isfinite(r)
    return nu, float(np.corrcoef(r[ok], d[ok, 0])[0, 1])
