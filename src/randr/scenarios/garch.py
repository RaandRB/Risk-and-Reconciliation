"""GARCH(1,1) per factor, a diagnostic beside the EWMA filter (README; V2.3 and V2.4 stay V2): EWMA is what scenarios use."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def _var_path(x, omega, alpha, beta):
    s2 = np.empty(len(x) + 1)
    s2[0] = x.var()
    for i, d in enumerate(x):
        s2[i + 1] = omega + alpha * d * d + beta * s2[i]
    return s2


def fit_garch11(x):
    """Gaussian maximum likelihood of s2' = omega + alpha x^2 + beta s2. Returns omega, alpha, beta, the forecast sigma for tomorrow and
    the log-likelihood. Parameters are fitted on x scaled to unit variance, so every factor uses the same starting point."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    sc = x.std()
    y = x / sc

    def nll(p):
        om, a, b = p
        if om <= 0 or a < 0 or b < 0 or a + b >= 0.9999:
            return 1e10
        s2 = _var_path(y, om, a, b)[:-1]
        return 0.5 * float(np.sum(np.log(s2) + y * y / s2))

    r = minimize(nll, [0.05, 0.08, 0.88], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-9, maxiter=2000))
    om, a, b = r.x
    sT = float(np.sqrt(_var_path(y, om, a, b)[-1])) * sc
    return dict(omega=float(om * sc**2), alpha=float(a), beta=float(b), sigma_T=sT, loglik=float(-r.fun - 0.5 * len(y) * np.log(2 * np.pi) - len(y) * np.log(sc)))
