"""What every pricer shares: the random numbers (so a scenario and its base reuse the same paths) and the model switches of part 4."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PricingContext:
    seed: int = 12345
    paths: int = 2 ** 15            # Monte Carlo paths (half of them antithetic)
    frozen_leverage: object = None  # a stored SLV leverage (pricing.slv.Leverage) reused instead of calibrating (the R4 proxy)
    var_rel: float = 0.05           # Var(realised variance) / E[...]^2 of the vol swap convexity benchmark (closed.volswap_fair), kept beside the Bergomi value
    eta: float = 0.5                # SLV mixing: 0 is the pure local vol, 1 the full Heston part (set by hand, P2)
    bins: int = 60                  # equal-count bins for E[V | S] in the SLV calibration
    bergomi: object = None          # pricing.bergomi.Bergomi overriding the stored parameters (tests)
    corr_bump: float = 0.0          # added to every off-diagonal basket correlation (the correlation sensitivity, part 7)
    steps: int | None = None        # override daily step count (pinned to n_{t-1} inside Level 2 Shapley)
