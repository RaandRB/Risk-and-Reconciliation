"""config/book.yaml -> Book. A position is a contract type of canonical.contracts.TYPES (plus INDEX holdings) with its terms and its lots:
the quantity changes on dates (the opening lot on the inception date, a scripted sale or purchase later). Quantity means: INDEX units,
BOND nominal in its currency, OPT contracts, CASH none (the balance is state), and +1 or -1 for an OTC trade (long or short its terms)."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from randr.canonical.contracts import TYPES

CONFIG = Path("config/book.yaml")
HOLDINGS = {"INDEX"}                       # held, not contracts of the registry: terms are {underlying_id, ccy}


@dataclass(frozen=True)
class Position:
    id: str
    type: str
    ccy: str
    terms: dict
    lots: tuple                            # ((date, quantity change), ...) in date order

    def qty(self, t) -> float:
        d = _date(t)
        return float(sum(q for ld, q in self.lots if ld <= d))


@dataclass(frozen=True)
class Book:
    inception: dt.date
    nav: float                             # SEK on the inception date
    cash_inception: float                  # SEK: the balance that makes NAV what it is on the inception date
    positions: tuple

    def of_type(self, *types):
        return [p for p in self.positions if p.type in types]

    def get(self, pid: str) -> Position:
        return next(p for p in self.positions if p.id == pid)


def _date(x) -> dt.date:
    return x.date() if hasattr(x, "date") and callable(x.date) else (x if isinstance(x, dt.date) else dt.date.fromisoformat(str(x)))


def _terms(code: str, raw: dict) -> dict:
    """Dates become dates; a registry type must give every required term (a new position is a yaml edit that must fit the schema)."""
    out = {k: (_date(v) if k.endswith(("_date", "expiry")) or k == "expiry" else v) for k, v in raw.items()}
    if code in TYPES and code not in HOLDINGS:
        missing = [t.name for t in TYPES[code].terms if t.required and t.name not in out and t.name != "ccy"]
        if missing:
            raise ValueError(f"{code} terms missing {missing}")
    return out


def load_book(path: Path = CONFIG) -> Book:
    c = yaml.safe_load(Path(path).read_text())
    pos = []
    for p in c["positions"]:
        terms = _terms(p["type"], p.get("terms", {}))
        lots = tuple(sorted((_date(l["date"]), float(l["qty"])) for l in p["lots"]))
        pos.append(Position(p["id"], p["type"], p["ccy"], terms, lots))
    return Book(_date(c["inception"]), float(c["nav"]), float(c["cash_inception"]), tuple(pos))
