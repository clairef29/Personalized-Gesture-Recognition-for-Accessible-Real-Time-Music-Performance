"""Aggregate LOPO runs over training seeds (0, 1, 2): mean and std across seeds, and paired
per-participant comparisons against our method (Wilcoxon signed-rank on seed-averaged values).

  python scripts/seeds.py      # writes results/seeds.json
"""
import json
import os

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OURS = "Prototypical encoder (ours)"
KS = ["1", "3", "5", "10"]
CONFIGS = {
    "ours": ["results/lopo", "results/lopo_s1", "results/lopo_s2"],
    "rest_every_episode": ["results/lopo_rest_s0", "results/lopo_rest_s1", "results/lopo_rest_s2"],
    "gru": ["results/lopo_gru", "results/lopo_gru_s1", "results/lopo_gru_s2"],
    "supcon": ["results/lopo_supcon", "results/lopo_supcon_s1", "results/lopo_supcon_s2"],
    "hagrid": ["results/lopo_hagrid"],
    "w8": ["results/lopo_w8_s0", "results/lopo_w8_s1", "results/lopo_w8_s2"],
}


def load_run(d):
    """Per participant: F1 per K, false triggers/min, hit rate (K=5 streaming)."""
    r = json.load(open(os.path.join(d, "results.json")))
    pids = sorted(r["per_participant"])
    norm = os.path.join(d, "results_normalized.json")
    if os.path.exists(norm):  # contrastive encoder: evaluated on L2-normalized embeddings
        n = json.load(open(norm))
        f1 = {"5": np.array([n["per_participant_k5"][p] for p in pids])}
        means = {k: n["per_K"][k][0] for k in KS}
        st = n["stream"]
    else:
        f1 = {k: np.array([r["per_participant"][p][OURS][k]["f1"] for p in pids]) for k in KS}
        means = {k: float(f1[k].mean()) for k in KS}
        st = r["stream"][OURS]
    return {"pids": pids, "f1": f1, "f1_mean": means,
            "ft": np.array([s["false_triggers_per_min"] for s in st]),
            "hit": np.array([s["rep_hit_rate"] for s in st]),
            "delay": np.array([s.get("onset_delay_ms") or np.nan for s in st])}


def main():
    os.chdir(ROOT)
    out = {}
    runs = {c: [load_run(d) for d in ds if os.path.exists(os.path.join(d, "results.json"))] for c, ds in CONFIGS.items()}
    base = runs["ours"]
    for c, rs in runs.items():
        o = {"n_seeds": len(rs)}
        for k in KS:
            v = [r["f1_mean"][k] for r in rs]
            o[f"f1_K{k}"] = [float(np.mean(v)), float(np.std(v))]
        for key in ("ft", "hit", "delay"):
            v = [np.nanmean(r[key]) for r in rs]
            o[key] = [float(np.mean(v)), float(np.std(v))]
            o[key + "_per_seed"] = [float(x) for x in v]
        o["f1_K5_per_seed"] = [float(r["f1_mean"]["5"]) for r in rs]
        if c != "ours":
            n = min(len(rs), len(base))
            for key, get in (("f1_K5", lambda r: r["f1"]["5"]), ("ft", lambda r: r["ft"]), ("hit", lambda r: r["hit"]),
                             ("delay", lambda r: r["delay"])):
                a = np.nanmean([get(r) for r in rs[:n]], 0)
                b = np.nanmean([get(r) for r in base[:n]], 0)
                ok = ~(np.isnan(a) | np.isnan(b))
                a, b = a[ok], b[ok]
                o[f"paired_{key}"] = {"mean_diff": float((a - b).mean()), "better_in": int((a > b).sum() if key not in ("ft", "delay") else (a < b).sum()),
                                      "n": len(a), "p": float(wilcoxon(a, b).pvalue)}
        out[c] = o
        print(c, json.dumps(o))
    with open("results/seeds.json", "w") as f:
        json.dump(out, f, indent=1)
    print("wrote results/seeds.json")


if __name__ == "__main__":
    main()
