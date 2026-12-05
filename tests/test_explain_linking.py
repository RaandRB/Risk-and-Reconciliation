"""Truth tests for Carino multi-period linking (E6, §A2)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from randr.explain.linking import carino_factors, link_period


def test_carino_factors_and_link_period_reconcile_to_compounded_return_and_sek_pnl():
    dates = pd.bdate_range("2026-01-05", periods=5)
    # Two instruments over 5 days with varying daily returns (including near-zero and negative)
    c_a = np.array([0.010, -0.004, 1e-10, 0.008, -0.002])
    c_b = np.array([0.005, 0.002, -1e-10, -0.003, 0.006])
    r = c_a + c_b
    R = float(np.prod(1.0 + r) - 1.0)

    k = carino_factors(r)
    assert float(np.sum(k * r)) == pytest.approx(R, abs=1e-12)
    # Near-zero return uses Taylor limit smoothly
    k_zero = carino_factors(np.array([0.0, 1e-12, -1e-12]))
    assert np.allclose(k_zero, 1.0, atol=1e-12)

    nav0 = 100_000_000.0
    navs = [nav0]
    for rt in r:
        navs.append(navs[-1] * (1.0 + rt))

    rows = []
    for t_idx, d in enumerate(dates):
        nav_p = navs[t_idx]
        for pid, c_val in (("A", c_a[t_idx]), ("B", c_b[t_idx])):
            rows.append(
                dict(
                    date=d,
                    id=pid,
                    type="INDEX",
                    ccy="SEK",
                    nav_prev=nav_p,
                    nav=navs[t_idx + 1],
                    price=c_val,
                    fx=0.0,
                    carry=0.0,
                    settle=0.0,
                    flow=0.0,
                    other=0.0,
                    contrib=c_val,
                    pnl_sek=c_val * nav_p,
                )
            )
    l1_df = pd.DataFrame(rows)
    linked = link_period(l1_df, "id")

    assert linked["contrib"].sum() == pytest.approx(R, abs=1e-12)
    assert linked["price"].sum() == pytest.approx(R, abs=1e-12)
    assert linked["pnl_sek"].sum() == pytest.approx(navs[-1] - nav0, abs=1e-6)
    assert linked["contrib_sek"].sum() == pytest.approx(navs[-1] - nav0, abs=1e-6)
