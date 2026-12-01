"""FHS building blocks: EWMA, PCA ordering, the component-count rule, weighted VaR/ES."""
from __future__ import annotations

import numpy as np

from randr.risk.measures import var_es
from randr.scenarios.fhs import NPC_MAX, ewma_sigma, n_components, pca


def test_ewma_constant_magnitude():
    dx = np.tile([0.01, -0.01], 200)
    path, tomorrow = ewma_sigma(dx)
    assert np.allclose(path, 0.01) and np.isclose(tomorrow, 0.01)


def test_ewma_skips_missing():
    dx = np.r_[np.full(100, 0.01), np.nan, np.full(10, 0.01)]
    path, _ = ewma_sigma(dx)
    assert np.isfinite(path).all()


def test_pca_orders_and_normalises():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((5000, 3)) * [3.0, 1.0, 0.1]
    ev, vec = pca(X)
    assert np.isclose(ev.sum(), 1) and (np.diff(ev) <= 0).all()
    assert abs(vec[0, 0]) > 0.99


def test_component_rule():
    assert n_components(np.array([0.9, 0.05, 0.05])) == 2
    assert n_components(np.array([0.95, 0.05])) == 1
    assert n_components(np.full(20, 0.05)) == NPC_MAX


def test_var_es_equal_weights():
    pnl = np.arange(1, 1001, dtype=float) - 500.5     # -499.5 .. 499.5
    var, es = var_es(pnl, np.full(1000, 1e-3), a=0.01)
    assert 489.5 <= var <= 490.5                      # 10th or 11th worst, depending on float rounding at exactly 1%
    assert np.isclose(es, np.mean(np.arange(490.5, 500.0, 1.0)))   # mean of the 10 worst
