"""Export the curves page's cached numbers and figures for the workbench board (decisions.yaml: board.numbers, figs).
Reads data/_cache/curves_figures.pkl; recomputes nothing. Run after build_curves_surfaces.py."""
import json
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "_cache" / "curves_figures.pkl"
OUT = ROOT / "data" / "board_numbers.json"
FIGS = ROOT / "workbench" / "board_figs"


def plain(x):
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    return x if isinstance(x, (int, float, str, bool)) or x is None else str(x)


def main():
    _, F, S = pickle.loads(CACHE.read_bytes())
    S = dict(S)
    S["q_div_1y"] = S["q_div"][1.0]
    S["q_fut_lo"] = min(q for _, _, q in S["q_fut"])
    S["q_fut_hi"] = max(q for _, _, q in S["q_fut"])
    S["vol_pca_rest"] = 100 - S["vol_pca3"]
    S["truth_rmse_jw"], S["truth_rmse_es"] = S["truth_rmse"]
    vs = S["vs"] = dict(S["vs"])
    vs["t_fit_ms"], vs["t_all_min"] = vs["t_fit"] * 1000, vs["t_all"] / 60
    OUT.write_text(json.dumps(plain(S)), encoding="utf-8")
    FIGS.mkdir(parents=True, exist_ok=True)
    for k, svg in F.items():
        (FIGS / f"{k}.svg").write_text(svg, encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)}: {len(S)} numbers; {len(F)} figures in {FIGS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
