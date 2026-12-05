"""The factor panel: units and the union business-day rule (R6)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from randr.scenarios.factors import changes, factor_panel, kind


def test_closed_day_carries_its_move_to_the_next_open_day():
    d = pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-06"])
    lv = pd.DataFrame({"par|A|1": [10.0, 11.0, 14.0, 15.0], "spot|B": [0.0, np.nan, 0.5, 0.7]}, index=d)
    c = changes(lv)
    assert list(c.index) == list(d[1:])
    assert list(c["par|A|1"]) == [1.0, 3.0, 1.0]
    assert np.allclose(c["spot|B"], [0.0, 0.5, 0.2])      # 2 Jan closed: 0, then 3 Jan takes the whole move


def test_a_redeemed_bond_has_no_change_after_its_last_print():
    d = pd.date_range("2025-01-01", periods=5)
    lv = pd.DataFrame({"z|X": [1.0, 2.0, 4.0, np.nan, np.nan], "spot|Y": range(5)}, index=d)
    c = changes(lv)
    assert c["z|X"].tolist()[:2] == [1.0, 2.0] and c["z|X"].iloc[2:].isna().all()


def test_panel_on_real_data_has_every_shocked_kind_in_its_unit():
    p = factor_panel("2025-06-02", "2025-12-01")
    assert {kind(c) for c in p} == {"par", "spot", "div", "fx", "z"}
    assert p.filter(like="par|").abs().stack().max() < 60                  # bp: a quote move in bp, not in decimal or percent
    assert 0 < p.filter(like="spot|").abs().stack().max() < 0.2           # log spot
    assert p.filter(like="fx|").shape[1] == 2                              # EURUSD is derived, not a factor
