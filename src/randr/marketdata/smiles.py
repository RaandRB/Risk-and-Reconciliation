"""Real smile shapes for the generator's implied vol surfaces.

The ATM level comes from the simulation: theta(T), the Bergomi forward variance integrated to T times a variance
risk premium. The shape around it comes from raw SPX option quotes (config/real_smiles, built by
scripts/build_smile_library.py): out-of-the-money mid quotes, implied vol on the put-call-parity forward, no
model fitted.

Dates. Synthetic business day i takes its shape from SPX trading day i of the library, counted from the end, so
the last synthetic day (27 Nov 2026) uses 29 Dec 2023 and the daily shape changes are real day-on-day changes.

Indices. Every index uses the same SPX shape, in vol-scaled moneyness. With y = k / sqrt(theta) (log-moneyness in
ATM standard deviations), one real slice e with ATM total variance theta_e has the shape
    s_e(y) = w_e(y sqrt(theta_e)) / theta_e,                     s_e(0) = 1,
and an index with ATM total variance theta(T) gets
    w(k, T) = theta(T) s(k / sqrt(theta(T)); T).
So a calmer or more volatile index gets the same smile in standard deviations, narrower or wider in strike.

Reading a real slice. Inside its quoted range (y_lo..y_hi) it is linear between the quotes (stored every 0.1
standard deviations); outside it continues linearly with the slope of its outer 0.5 standard deviations, in w
clipped to [-2, 0] on the put side and [0, 2] on the call side (Lee). Between expiries the shape is linear in T;
before the first or after the last kept expiry it is that expiry's shape.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

LIBRARY = Path(__file__).resolve().parents[3] / "config" / "real_smiles" / "spx_smiles.parquet"
EDGE = 0.5   # extrapolation slope from the outer 0.5 ATM standard deviations of the quotes


def _slice_s(Y, s, ylo, yhi, theta, y):
    """One real slice: s on the storage grid Y (NaN outside ylo..yhi) -> s at y, controlled outside the quotes."""
    ok = ~np.isnan(s)
    Yq, sq = Y[ok], s[ok]
    a, b = max(ylo, Yq[0]), min(yhi, Yq[-1])
    sa, sb = np.interp([a, b], Yq, sq)
    rt = np.sqrt(theta)
    gl = np.clip((np.interp(a + EDGE, Yq, sq) - sa) / EDGE, -2 / rt, 0.0)   # ds/dy = (dw/dk) / sqrt(theta)
    gr = np.clip((sb - np.interp(b - EDGE, Yq, sq)) / EDGE, 0.0, 2 / rt)
    out = np.interp(y, Yq, sq)
    out = np.where(y < a, sa + gl * (y - a), out)
    return np.where(y > b, sb + gr * (y - b), out)


class SmileShapes:
    def __init__(self, n_days: int, path: Path = LIBRARY):
        d = pd.read_parquet(path)
        n_lib = d.day.max() + 1
        if n_lib < n_days:
            raise ValueError(f"smile library has {n_lib} days, the market needs {n_days}")
        d = d[d.day >= n_lib - n_days].assign(day=lambda x: x.day - (n_lib - n_days))
        scol = [c for c in d.columns if c.startswith("s")]
        self.Y = np.array([float(c[1:]) for c in scol])
        self.real_date = pd.DatetimeIndex(d.groupby("day").real_date.first().values)
        self._T, self._S, self._meta = [], [], []
        for _, g in d.groupby("day", sort=True):
            self._T.append(g["T"].values)
            self._S.append(g[scol].values.astype(float))
            self._meta.append(g[["y_lo", "y_hi", "theta"]].values)

    def shape(self, i: int, T: float, y: np.ndarray) -> np.ndarray:
        """s(y; T) on synthetic day i: w / theta at y = k / sqrt(theta) ATM standard deviations."""
        Te = self._T[i]
        j = int(np.clip(np.searchsorted(Te, T) - 1, 0, len(Te) - 1))
        j2 = min(j + 1, len(Te) - 1)
        lam = 0.0 if j2 == j else float(np.clip((T - Te[j]) / (Te[j2] - Te[j]), 0, 1))
        y = np.atleast_1d(np.asarray(y, float))
        s = [_slice_s(self.Y, self._S[i][e], *self._meta[i][e], y) for e in (j, j2)]
        return (1 - lam) * s[0] + lam * s[1]

    def w(self, i: int, theta: float, T: float, k: np.ndarray) -> np.ndarray:
        """Total variance at log-moneyness k for an index with ATM total variance theta at expiry T."""
        return theta * self.shape(i, T, np.asarray(k, float) / np.sqrt(theta))

    def vol(self, i: int, theta: float, T: float, k: np.ndarray) -> np.ndarray:
        return np.sqrt(self.w(i, theta, T, k) / T)
