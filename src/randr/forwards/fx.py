"""FX forward by covered interest parity, no cross-currency basis (decision C1)."""
from __future__ import annotations

import numpy as np


def fx_forward(spot: float, dom, foreign, T) -> np.ndarray:
    """F(T) = S P_foreign(0,T) / P_domestic(0,T) for a spot quoted as domestic currency per unit of foreign
    (EURSEK = SEK per EUR: domestic SEK, foreign EUR). dom and foreign have .df(t), the OIS curves of the two currencies."""
    T = np.atleast_1d(np.asarray(T, float))
    return spot * foreign.df(T) / dom.df(T)
