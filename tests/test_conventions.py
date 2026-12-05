"""Truth tests for conventions (A5, A7): day counts, calendars, rolls and schedules against hand-computed values."""
import datetime as dt

import pytest

from randr.conventions.calendar import adjust, calendar, joint
from randr.conventions.daycount import yf
from randr.conventions.instruments import SWAPS, BondTerms, bond_flows, swap_legs
from randr.conventions.schedule import add_months, schedule

D = dt.date


def test_30_360_across_end_of_february():
    # 30E/360: day 31 counts as 30, end of February is not moved
    assert yf(D(2024, 2, 29), D(2024, 8, 31), "30/360") == pytest.approx(181 / 360, abs=0)
    assert yf(D(2023, 1, 31), D(2023, 2, 28), "30/360") == pytest.approx(28 / 360, abs=0)
    assert yf(D(2023, 2, 28), D(2024, 2, 29), "30/360") == pytest.approx(361 / 360, abs=0)


def test_act_bases():
    assert yf(D(2024, 1, 1), D(2025, 1, 1), "ACT/360") == 366 / 360
    assert yf(D(2024, 1, 1), D(2025, 1, 1), "ACT/365F") == 366 / 365


def test_act_act_icma_short_front_stub():
    # annual bond, issued 2024-03-15, coupons every 20 Nov: the stub is measured in the notional period
    # 2023-11-20 to 2024-11-20 (366 days); 250 days of stub, 78 days accrued on 2024-06-01
    t = BondTerms(coupon=3.0, maturity=D(2030, 11, 20), ccy="EUR", issue=D(2024, 3, 15))
    assert yf(D(2024, 3, 15), D(2024, 11, 20), "ACT/ACT ICMA", ref=(D(2023, 11, 20), D(2024, 11, 20))) == 250 / 366
    f = bond_flows(t, D(2024, 6, 1))
    assert f.amount[0] == pytest.approx(3.0 * 250 / 366, abs=1e-14)
    assert f.accrued == pytest.approx(3.0 * 78 / 366, abs=1e-14)
    assert list(f.amount[1:-1]) == [3.0] * 5 and f.amount[-1] == 103.0


def test_end_of_month_semiannual_coupons_are_regular():
    """Maturity 31 Aug: the coupon dates are 28 Feb / 31 Aug; stepping back six months from 28 Feb would give 28 Aug (184 days, not 181) and a coupon of 1.9674."""
    t = BondTerms(coupon=4.0, maturity=D(2030, 8, 31), ccy="EUR", freq=2)
    f = bond_flows(t, D(2026, 11, 27))
    assert set(f.amount[:-1]) == {2.0} and f.amount[-1] == 102.0
    assert f.accrued == pytest.approx(2.0 * (D(2026, 11, 27) - D(2026, 8, 31)).days / (D(2027, 2, 28) - D(2026, 8, 31)).days, abs=1e-14)


def test_regular_coupon_is_coupon_over_freq():
    f = bond_flows(BondTerms(coupon=2.5, maturity=D(2031, 5, 12), ccy="SEK"), D(2026, 11, 27))
    assert set(f.amount[:-1]) == {2.5} and f.amount[-1] == 102.5
    assert f.accrued == pytest.approx(2.5 * (D(2026, 11, 27) - D(2026, 5, 12)).days / 365, abs=1e-14)


def test_modified_following_at_month_end():
    # TARGET: Good Friday 2024-03-29 and Easter Monday 2024-04-01; following leaves March, so roll back to the 28th
    assert adjust(D(2024, 3, 29), "F", calendar("TARGET")) == D(2024, 4, 2)
    assert adjust(D(2024, 3, 29), "MF", calendar("TARGET")) == D(2024, 3, 28)
    # Sweden: New Year's Eve 2025-12-31 is closed, 2026-01-01 a holiday; TARGET is open on the 31st
    assert adjust(D(2025, 12, 31), "MF", calendar("SE")) == D(2025, 12, 30)
    assert adjust(D(2025, 12, 31), "MF", calendar("TARGET")) == D(2025, 12, 31)
    j = calendar(joint("TARGET", "SE"))
    assert adjust(D(2025, 12, 31), "MF", j) == D(2025, 12, 30)
    assert adjust(D(2024, 3, 29), "MF", j) == D(2024, 3, 28)


def test_business_day_add():
    # spot T+2 over Easter on TARGET: Thursday 2024-03-28 -> Wednesday 2024-04-03
    assert calendar("TARGET").add(D(2024, 3, 28), 2) == D(2024, 4, 3)


def test_schedule_backward_short_front_stub_no_drift():
    s = schedule(D(2024, 3, 15), D(2026, 1, 31), 6, calendar("TARGET"), "U")
    assert s.unadjusted == (D(2024, 3, 15), D(2024, 7, 31), D(2025, 1, 31), D(2025, 7, 31), D(2026, 1, 31))
    assert add_months(D(2024, 1, 31), 1) == D(2024, 2, 29)


def test_swap_legs_follow_the_card():
    # EURIBOR 6M 2Y: fixed annual 30/360, float semi-annual ACT/360, start T+2, no payment lag
    l = swap_legs(D(2026, 11, 27), "2Y", SWAPS["EUR.IRS.EURIBOR6M"])
    assert l.start == D(2026, 12, 1) and len(l.a) == 2 and len(l.ts) == 4
    assert l.a[0] == 1.0 and (l.tp == l.te[1::2]).all()
    # ESTR OIS 6M: one period, paid two TARGET days after the end
    o = swap_legs(D(2026, 11, 27), "6M", SWAPS["EUR.OIS.ESTR"])
    assert len(o.a) == 1 and o.end == D(2027, 6, 1)
    assert o.fp[0] * 365 == (D(2027, 6, 3) - D(2026, 11, 27)).days
