"""Spot rate to SEK from the FX pairs the market carries (EURUSD, USDSEK, and EURSEK when quoted)."""
from __future__ import annotations


def to_sek(fx: dict, ccy: str) -> float:
    """SEK per one unit of ccy from a dict pair id -> mid."""
    if ccy == "SEK":
        return 1.0
    if ccy == "USD":
        return fx["FX.USDSEK"]
    if ccy == "EUR":
        return fx["FX.EURSEK"] if "FX.EURSEK" in fx else fx["FX.EURUSD"] * fx["FX.USDSEK"]
    raise KeyError(ccy)
