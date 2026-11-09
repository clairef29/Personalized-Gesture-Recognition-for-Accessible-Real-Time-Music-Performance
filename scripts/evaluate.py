"""Few-shot evaluation on held-out participants; writes results/*.json and LaTeX table rows.

  python scripts/evaluate.py --own data/raw --test P05,P06 --proto checkpoints/proto_ft.pt \
      --ce checkpoints/ce_pre.pt --ks 1,3,5,10 --episodes 20
Methods without their checkpoint are skipped (k-NN and MLP need none).
Add --robustness for constrained conditions + synthetic tremor, --stream for false triggers/min.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gesture.data import load_participants  # noqa: E402
from gesture.evaluation import evaluate_method, stream_eval  # noqa: E402
from gesture.fewshot import KNNRaw, LinearProbe, PerUserMLP, PrototypeClassifier  # noqa: E402
from gesture.models import load_encoder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--own", default="data/raw")
    ap.add_argument("--test", required=True, help="comma-separated held-out participants")
    ap.add_argument("--proto", help="prototypical encoder checkpoint (ours)")
    ap.add_argument("--supcon", help="supervised-contrastive encoder checkpoint (ablation)")
    ap.add_argument("--ce", help="cross-entropy pretrained encoder (baseline 3)")
    ap.add_argument("--ks", default="1,3,5,10")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--alpha", type=float, default=1.5, help="rejection threshold multiplier")
    ap.add_argument("--robustness", action="store_true")
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--W", type=int, default=16)
    ap.add_argument("--out", default="results/eval.json")
    args = ap.parse_args()

    device = "cpu"
    encs = {}
    for name in ("proto", "supcon", "ce"):
        if getattr(args, name):
            encs[name], cfg = load_encoder(getattr(args, name), device)
            assert cfg["W"] == args.W, f"{name} checkpoint trained with W={cfg['W']}"
    parts = load_participants(args.own, W=args.W)
    test = {p: parts[p] for p in args.test.split(",") if p}
    for p, conds in test.items():
        for c, w in conds.items():
            G = len(w["label_names"]) - 2
            print(f"{p}/{c}: {len(w['X'])} windows, {G} gestures, {w['n_dropped']} dropped (no hand), "
                  f"{(w['y'] < 0).sum()} ambiguous")

    methods = {"k-NN on keypoints": lambda: KNNRaw(), "Per-user MLP": lambda: PerUserMLP()}
    if "ce" in encs:
        methods["Pretrained + fine-tuned"] = lambda: LinearProbe(encs["ce"], device)
    if "supcon" in encs:
        methods["SupCon encoder"] = lambda: PrototypeClassifier(encs["supcon"], device, args.alpha)
    if "proto" in encs:
        methods["Prototypical, no threshold"] = lambda: PrototypeClassifier(encs["proto"], device, None)
        methods["Prototypical encoder (ours)"] = lambda: PrototypeClassifier(encs["proto"], device, args.alpha)

    ks = [int(k) for k in args.ks.split(",")]
    results = {"main": {}, "robustness": {}, "stream": {}}
    for name, make in methods.items():
        results["main"][name] = {}
        for K in ks:
            r = evaluate_method(make, test, K, args.episodes)
            results["main"][name][K] = r
            print(f"{name:<30} K={K:<3} " + (f"F1 {r['f1']:.3f} ± {r['f1_std']:.3f}  acc {r['acc']:.3f}" if r else "n/a (not enough reps)"))

    if args.robustness:
        K = 5 if 5 in ks else ks[0]
        conds = sorted({c for p in test.values() for c in p})
        for name, make in methods.items():
            row = {c: evaluate_method(make, test, K, args.episodes, condition=c) for c in conds}
            for amp in (0.05, 0.1, 0.2):
                row[f"tremor_{amp}"] = evaluate_method(make, test, K, args.episodes, tremor_amp=amp)
            results["robustness"][name] = row
            print(name, {k: round(v["f1"], 3) for k, v in row.items() if v})

    if args.stream:
        K = 5 if 5 in ks else ks[0]
        for name, make in methods.items():
            rows = []
            for p, conds in test.items():
                w = conds.get("normal")
                if w is None or "recording" not in w:
                    continue  # streaming needs a single recording per condition
                r = stream_eval(make, w, w["recording"], K, args.W)
                if r:
                    rows.append(r)
            if rows:
                results["stream"][name] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
                print(name, {k: round(v, 3) for k, v in results["stream"][name].items()})

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1, default=float)
    print("\nLaTeX rows (macro-F1):")
    for name, row in results["main"].items():
        cells = [f"{row[K]['f1']:.2f}" if row[K] else "--" for K in ks]
        print(f"    {name:<32} & " + " & ".join(cells) + r" \\")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
