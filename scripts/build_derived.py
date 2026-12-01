"""Compute the daily batch (curves, Z-spreads, SVI-JW fits, repaired vol grids, checks) into data/derived. Incremental.

    uv run python scripts/build_derived.py              # only the days not yet stored (all of them if the model code changed)
    uv run python scripts/build_derived.py --rebuild    # everything, e.g. after data/canonical was rebuilt
"""
import sys

from randr.market import batch

if __name__ == "__main__":
    r = batch.run_daily(rebuild="--rebuild" in sys.argv)
    print(r)
