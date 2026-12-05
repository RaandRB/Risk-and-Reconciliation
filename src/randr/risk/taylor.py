"""Delta-gamma(-vega) VaR from the sensitivities (decision R3's side columns): the P&L of a scenario is approximated by the factor deltas and diagonal gammas times
the scenario's moves, P&L_i = sum_f delta_f m_if + gamma_f m_if^2 / 2, with the vol PCA scores carrying the vega. The same weights, so the Euler and tail code are shared.
The plain historical column is the same Taylor on the unfiltered moves of the blocks (a full plain revaluation of the book is V2.14; --plain-hs revalues the barrier alone). The moves are `Scenarios.plain_moves()`."""
from __future__ import annotations

import numpy as np
import pandas as pd


def taylor_pnl(sens: pd.DataFrame, moves, factors, positions) -> pd.DataFrame:
    """scenario x position P&L from sens (indexed by (name, position), columns delta and gamma) and moves (scenario x factor, in the factors' units)."""
    m = np.nan_to_num(np.asarray(moves, float))
    fx = {f: k for k, f in enumerate(factors)}
    out = np.zeros((m.shape[0], len(positions)))
    col = {p: k for k, p in enumerate(positions)}
    for (f, p), r in sens[["delta", "gamma"]].iterrows():
        if f in fx:
            x = m[:, fx[f]]
            out[:, col[p]] += r.delta * x + 0.5 * r.gamma * x * x
    return pd.DataFrame(out, columns=list(positions))
