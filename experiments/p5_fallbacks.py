"""P5: count the slices whose SVI-JW refit fails Durrleman on today's scenario grids (both horizons), and the refit error of those slices.
    uv run python experiments/p5_fallbacks.py <label>      # prints and saves /tmp/p5_<label>.json"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from randr.market.snapshot import load_snapshot
from randr.scenarios.shock import HORIZONS, Scenarios
from randr.scenarios.vol import scenario_grid  # noqa
from randr.surfaces.grid import GT
from randr.surfaces.surface import Surface

_S = {}

def _grid(args):
    u, W = args
    s = Surface.from_grid(W)
    e = np.abs(s.refit_error()).max(axis=1) * 1e4
    return u, [(j, k, float(e[j])) for j, k in enumerate(s.kinds)], s.n_cross

if __name__ == "__main__":
    snap = load_snapshot("2025-12-01")
    out = {}
    for h in HORIZONS:
        sc = Scenarios(snap, h)
        jobs = []
        for i in range(len(sc)):
            mv = dict(zip(sc.factors, sc.moves[i]))
            for u, pc in sc.vol.items():
                v = np.array([mv.get(f"vol|{u}|{k}", 0.0) for k in range(pc.npc)])
                W = scenario_grid(snap.vols[u], pc.E @ v)[0] if v.any() else snap.vols[u]
                jobs.append((u, W))
        with ProcessPoolExecutor(10) as ex:
            res = list(ex.map(_grid, jobs, chunksize=20))
        fb = [(u, j, e, k) for u, ks, _ in res for j, k, e in ks if k != "svi"]
        out[h] = dict(grids=len(res), slices=len(res) * len(GT), fallback_slices=len(fb),
                      grids_with_fallback=sum(any(k != "svi" for _, k, _ in ks) for _, ks, _ in res),
                      fb_err_median_bp=float(np.median([e for *_, e, _k in fb])) if fb else None,
                      fb_err_max_bp=float(max(e for *_, e, _k in fb)) if fb else None,
                      by_tenor={int(j): sum(1 for _, jj, _, _ in fb if jj == j) for j in range(5)})
        print(h, out[h], flush=True)
    json.dump(out, open(f"/tmp/p5_{sys.argv[1]}.json", "w"), indent=1)
