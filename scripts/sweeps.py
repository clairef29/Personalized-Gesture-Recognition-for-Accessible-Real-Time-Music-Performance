"""Sweeps on top of the LOPO checkpoints (run scripts/lopo.py first).

  alpha       macro-F1 of the thresholded prototype classifier vs. alpha, for each K
  hysteresis  streaming false triggers/min, hit rate and chord onset delay vs. n_on (K=5)
  tremor      macro-F1 of every method vs. synthetic tremor amplitude (K=5)

  python scripts/sweeps.py alpha hysteresis tremor
Results go to results/lopo/sweeps.json; the encoder of fold p is results/lopo/proto_without_p.pt.
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from gesture.augment import tremor  # noqa: E402
from gesture.data import load_participants  # noqa: E402
from gesture.evaluation import evaluate_method, stream_eval  # noqa: E402
from gesture.fewshot import KNNRaw, PerUserMLP, PrototypeClassifier, embed  # noqa: E402
from gesture.models import load_encoder, pick_device  # noqa: E402

warnings.filterwarnings("ignore")
IDENT = nn.Identity()


def add_tremor(X, amp, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        return tremor(torch.as_tensor(X), amp=(amp, amp)).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+", choices=["alpha", "hysteresis", "tremor"])
    ap.add_argument("--own", default="data/raw")
    ap.add_argument("--ckpt-dir", default="results/lopo")
    ap.add_argument("--ks", default="1,3,5,10")
    ap.add_argument("--alphas", default="1,1.25,1.5,2,2.5,3,4,6")
    ap.add_argument("--n-ons", default="1,2,3,4,6")
    ap.add_argument("--amps", default="0,0.05,0.1,0.15,0.2,0.3")
    ap.add_argument("--alpha", type=float, default=1.5)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--W", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/lopo/sweeps.json")
    args = ap.parse_args()
    os.chdir(ROOT)
    device = pick_device(args.device)
    parts = load_participants(args.own, W=args.W, conditions=["normal"])
    pids = sorted(p for p in parts if p != "TEST" and "normal" in parts[p])
    ks = [int(k) for k in args.ks.split(",")]
    out = json.load(open(args.out)) if os.path.exists(args.out) else {}
    out["participants"] = pids

    if "alpha" in args.what:
        alphas = [float(a) for a in args.alphas.split(",")]
        res = {p: {} for p in pids}
        for p in pids:
            enc, _ = load_encoder(os.path.join(args.ckpt_dir, f"proto_without_{p}.pt"), device)
            w = parts[p]["normal"]
            we = dict(w, X=embed(enc, w["X"], device))
            for K in ks:
                res[p][K] = {}
                for a in alphas:
                    r = evaluate_method(lambda: PrototypeClassifier(IDENT, "cpu", a), {p: {"normal": we}},
                                        K, args.episodes, seed=args.seed)
                    res[p][K][a] = r["f1"] if r else None
            print(p, {K: max(res[p][K], key=res[p][K].get) for K in ks}, flush=True)
        out["alpha"] = res
        for K in ks:
            print(f"K={K}: " + "  ".join(f"a={a}: {np.mean([res[p][K][a] for p in pids]):.3f}" for a in alphas))

    if "hysteresis" in args.what:
        n_ons = [int(n) for n in args.n_ons.split(",")]
        res = {}
        for p in pids:
            enc, _ = load_encoder(os.path.join(args.ckpt_dir, f"proto_without_{p}.pt"), device)
            w = parts[p]["normal"]
            res[p] = {}
            for n in n_ons:
                r = stream_eval(lambda: PrototypeClassifier(enc, device, args.alpha), w, w["recording"], 5, args.W,
                                n_on=n, n_off=3, seed=args.seed)
                res[p][n] = r
            print(p, {n: (round(r["false_triggers_per_min"], 1), round(r["rep_hit_rate"], 2), r["onset_delay_ms"])
                      for n, r in res[p].items()}, flush=True)
        out["hysteresis"] = res
        for n in n_ons:
            rs = [res[p][n] for p in pids]
            print(f"n_on={n}: {np.mean([r['false_triggers_per_min'] for r in rs]):.2f} false/min, "
                  f"hit {np.mean([r['rep_hit_rate'] for r in rs]):.2f}, "
                  f"onset delay {np.mean([r['onset_delay_ms'] for r in rs if r['onset_delay_ms'] is not None]):.0f} ms")

    if "tremor" in args.what:
        amps = [float(a) for a in args.amps.split(",")]
        methods = ["k-NN on keypoints", "Per-user MLP", "Prototypical, no threshold", "Prototypical encoder (ours)"]
        res = {m: {a: {} for a in amps} for m in methods}
        for p in pids:
            enc, _ = load_encoder(os.path.join(args.ckpt_dir, f"proto_without_{p}.pt"), device)
            w = parts[p]["normal"]
            for a in amps:
                # tremor in enrollment and use alike: the user has it throughout
                wt = dict(w, X=add_tremor(w["X"], a, args.seed) if a else w["X"])
                we = dict(wt, X=embed(enc, wt["X"], device))
                makers = {methods[0]: (KNNRaw, wt), methods[1]: (PerUserMLP, wt),
                          methods[2]: (lambda: PrototypeClassifier(IDENT, "cpu", None), we),
                          methods[3]: (lambda: PrototypeClassifier(IDENT, "cpu", args.alpha), we)}
                for m, (make, ww) in makers.items():
                    r = evaluate_method(make, {p: {"normal": ww}}, 5, args.episodes, seed=args.seed)
                    res[m][a][p] = r["f1"]
            print(p, "done", flush=True)
        out["tremor"] = res
        for m in methods:
            print(f"{m:<30} " + "  ".join(f"{a}: {np.mean(list(res[m][a].values())):.3f}" for a in amps))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
