"""Compute and store Stage 3 Level 1 and Level 2 explain tables in data/derived/."""
from __future__ import annotations

import argparse

from randr.canonical import derived
from randr.explain.l1 import run_l1
from randr.explain.l2 import check_l2_tolerances, run_l2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=None, help="Process pool workers for Level 2")
    ap.add_argument("--l1-only", action="store_true", help="Only compute/verify explain_l1")
    args = ap.parse_args()

    if not derived.current("explain_l1"):
        l1 = run_l1()
        derived.write("explain_l1", l1)
    else:
        l1 = derived.read("explain_l1")

    if not args.l1_only:
        l2 = run_l2(l1_df=l1, max_workers=args.workers)
        check_l2_tolerances(l2)
        n = derived.write("explain_l2", l2)
        print(f"Wrote explain_l2: {n} rows across {l2['date'].nunique()} days.")


if __name__ == "__main__":
    main()
