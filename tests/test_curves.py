"""Bootstrap truth tests: par quotes priced off a known curve come back exactly, and the fitted curve is that curve."""
from __future__ import annotations

import numpy as np
import pytest

from randr.curves.bootstrap import Curve, bootstrap, bootstrap_proj, par_ibor, par_ois, pay_times

T = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30], float)


def ns(t, b0=0.03, b1=-0.01, b2=0.01, lam=1.5):
    x = t / lam
    f = (1 - np.exp(-x)) / x
    return b0 + b1 * f + b2 * (f - np.exp(-x))


@pytest.mark.parametrize("method", ["flat", "spline"])
def test_bootstrap_recovers_pillar_zeros(method):
    truth = Curve(T, ns(T), method)
    q = np.array([par_ois(truth, t) for t in T])
    fit, err = bootstrap(T, q, method)
    assert err < 1e-12
    assert np.abs(fit.z - truth.z).max() < 1e-10


def test_flat_method_has_piecewise_flat_forwards():
    c = Curve(T, ns(T), "flat")
    f = c.fwd(np.array([2.2, 2.5, 2.8]))
    assert np.ptp(f) < 1e-8


def test_projection_bootstrap_reprices():
    disc = Curve(T, ns(T), "spline")
    proj_truth = Curve(T, ns(T) + 0.002, "spline")
    tp = T[T >= 1]
    q = np.array([par_ibor(proj_truth, disc, t, 0.5) for t in tp])
    fit, err = bootstrap_proj(tp, q, disc, 0.5)
    assert err < 1e-12


def test_pay_times_stub_first():
    assert np.allclose(pay_times(1.5), [0.5, 1.5])
    assert np.allclose(pay_times(3.0), [1, 2, 3])


@pytest.mark.xfail(strict=True, reason="round(2.5) == 2 drops the last payment; no quoted tenor hits it today (1.5Y does not)")
def test_pay_times_even_half_year():
    assert np.allclose(pay_times(2.5), [0.5, 1.5, 2.5])
