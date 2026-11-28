"""Draw generator parameters once from the ranges in config/generator.yaml."""
from __future__ import annotations

from typing import Any

import numpy as np


def draw(spec: Any, rng: np.random.Generator) -> Any:
    """A two-number list [lo, hi] becomes one uniform draw; dicts recurse; anything else is kept."""
    if isinstance(spec, dict):
        return {k: draw(v, rng) for k, v in spec.items()}
    if (isinstance(spec, list) and len(spec) == 2
            and all(isinstance(x, (int, float)) for x in spec)):
        return float(rng.uniform(spec[0], spec[1]))
    return spec
