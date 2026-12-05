"""Bonds off the OIS curve plus one constant Z-spread per bond (C5).

dirty = sum_i c_i P(0, t_i) exp(-z t_i), with the cash flows and accrued interest from conventions.bond_flows
(ACT/ACT ICMA). The Z-spread is the z that reprices the bond's dirty price; it is the bond's own risk factor.
"""
from __future__ import annotations

import datetime as dt

import numpy as np

from randr.conventions.instruments import BondFlows, BondTerms, bond_flows

from .curve import Curve

__all__ = ["BondTerms", "bond_cashflows", "dirty", "zspread"]


def bond_cashflows(terms: BondTerms, date: dt.date) -> BondFlows:
    return bond_flows(terms, date)


def dirty(flows: BondFlows, curve: Curve, z: float) -> float:
    return float((flows.amount * curve.df(flows.t) * np.exp(-z * flows.t)).sum())


def zspread(flows: BondFlows, curve: Curve, dirty_price: float, tol: float = 1e-13) -> float:
    """The constant spread over the curve that reprices dirty_price (Newton; the price is convex and falling in z)."""
    P = flows.amount * curve.df(flows.t)
    z = 0.0
    for _ in range(50):
        e = P * np.exp(-z * flows.t)
        f, d = e.sum() - dirty_price, -(e * flows.t).sum()
        step = f / d
        z -= step
        if abs(step) < tol:
            break
    return float(z)
