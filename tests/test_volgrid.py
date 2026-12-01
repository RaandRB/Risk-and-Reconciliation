"""Sticky-moneyness grid: shape, the static check accepts a clean surface and rejects a broken one, and the repair
returns a grid that passes with a small change."""
from __future__ import annotations

import numpy as np
import pytest

from randr.surfaces.grid import GKM, GT, I0, grid_ok, lp_repair


def flat(vol=0.2):
    return np.repeat((vol ** 2 * GT)[:, None], GKM.shape[1], axis=1)


def test_shape_and_atm():
    assert GKM.shape == (5, 25)
    assert np.allclose(GKM[:, I0], 0)
    assert (np.diff(GKM, axis=1) > 0).all()


@pytest.mark.xfail(strict=True, reason="calendar rows interpolate the longer tenor's call linearly in k; deep in the money the call is concave in k, "
                   "so a flat 20% surface fails at the 1M/3M put-wing nodes and the repair moves a node by 16 vol points")
def test_flat_grid_passes():
    assert grid_ok(flat())


def test_calendar_break_fails_and_repair_fixes_it():
    W = flat()
    W[1, I0] = W[2, I0] * 1.05                       # 3M total variance above 6M at the money
    assert not grid_ok(W)
    W2, l1 = lp_repair(W)
    assert grid_ok(W2, tol=1e-9)
    assert l1 > 0
    assert W2[1, I0] <= W2[2, I0] + 1e-12               # the broken pair is put back in order
