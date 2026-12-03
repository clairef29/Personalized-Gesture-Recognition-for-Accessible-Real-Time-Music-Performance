"""Leave-one-participant-out (LOPO) evaluation: the milestone results table.

For each participant p: train the prototypical encoder on all other participants (no public
data), then evaluate every method on p with K-shot episodes, plus a streaming replay for
false triggers per minute. Writes results/lopo/results.json and two LaTeX tables that the
milestone \\input's.

  python scripts/lopo.py                       # all participants except TEST
  python scripts/lopo.py --participants P01,P02,P03 --epochs 20
  python scripts/lopo.py --skip-train          # reuse checkpoints already in results/lopo
"""
import argparse
import json
import os
import subprocess
import sys
import warnings

import numpy as np
import torch.nn as nn

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from gesture.data import load_participants  # noqa: E402
from gesture.evaluation import evaluate_method, stream_eval  # noqa: E402
from gesture.fewshot import KNNRaw, LinearProbe, PerUserMLP, PrototypeClassifier, default_alpha, embed  # noqa: E402
from gesture.models import load_encoder, pick_device  # noqa: E402

warnings.filterwarnings("ignore")  # sklearn MLP convergence warnings at small K

METHODS = ["k-NN on keypoints", "Per-user MLP", "Prototypical, no threshold", r"Prototypical, fixed $\alpha=1.5$",
           "Prototypical encoder (ours)"]
OURS, FIXED = METHODS[-1], METHODS[3]
PROBE = "Pretrained + linear head"
ALPHA_GRID = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, None]  # None = no threshold


def train_fold(args, others, ckpt):
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "train.py"), "--own", args.own,
           "--train", ",".join(others), "--loss", args.loss, "--arch", args.arch, "--epochs", str(args.epochs),
           "--episodes", str(args.train_episodes), "--W", str(args.W), "--device", args.device,
           "--seed", str(args.seed), "--out", ckpt] + (["--init", args.init] if args.init else []) + \
        (["--rest-every-episode"] if args.rest_every_episode else [])
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def fmt(vals, best=False):
    if not vals:
        return "--"
    m, s = np.mean(vals), np.std(vals)
    cell = f"{m:.2f}"
    if best:
        cell = r"\textbf{" + cell + "}"
    return cell + (r"\,{\scriptsize$\pm$" + f"{s:.2f}" + "}" if len(vals) > 1 else "")


def write_tables(res, stream, pids, ks, args):
    n = len(pids)
    means = {m: {K: np.mean(res[m][K]) if res[m][K] else -1 for K in ks} for m in METHODS}
    best = {K: max(means[m][K] for m in METHODS) for K in ks}
    rows = []
    for m in METHODS:
        cells = [fmt(res[m][K], res[m][K] and abs(means[m][K] - best[K]) < 1e-9) for K in ks]
        rows.append(f"    {m:<30} & " + " & ".join(cells) + r" \\")
    head = " & ".join(f"$K={K}$" for K in ks)
    table = "\n".join([
        r"\begin{table}[h]", r"  \centering", r"  \begin{tabular}{l" + "c" * len(ks) + "}",
        r"    \toprule", f"    Method & {head} \\\\", r"    \midrule", *rows,
        r"    \bottomrule", r"  \end{tabular}",
        r"  \caption{Macro-F1 over each participant's gestures plus ``no gesture'', on held-out "
        f"participants (leave-one-participant-out, mean $\\pm$ std over {n} participants, "
        f"{args.episodes} episodes each). Our encoder is trained on the other participants only, "
        r"without public data. Ours selects the threshold scale $\alpha$ for each $K$ on the other "
        r"participants (nested; no threshold at $K=1$). Best per column in bold.}",
        r"  \label{tab:results}", r"\end{table}", ""])

    srows = []
    for m in METHODS:
        if not stream.get(m):
            continue
        ft = [r["false_triggers_per_min"] for r in stream[m]]
        hit = [r["rep_hit_rate"] for r in stream[m]]
        wrong = [r["wrong_gesture_triggers"] for r in stream[m]]
        srows.append(f"    {m:<30} & {fmt(ft)} & {fmt(hit)} & {np.mean(wrong):.1f}" + r" \\")
    stable = "\n".join([
        r"\begin{table}[h]", r"  \centering", r"  \begin{tabular}{lccc}", r"    \toprule",
        r"    Method & False triggers/min $\downarrow$ & Hit rate $\uparrow$ & Wrong triggers $\downarrow$ \\",
        r"    \midrule", *srows, r"    \bottomrule", r"  \end{tabular}",
        f"  \\caption{{Streaming replay of each held-out recording frame by frame with hysteresis "
        f"($n_\\text{{on}} = n_\\text{{off}} = 3$), $K={args.stream_k}$. False triggers are chord onsets "
        f"during rest, transitions or free movement, per minute of that time; hit rate is the fraction "
        f"of held-out gesture repetitions that triggered the right chord; wrong triggers are onsets of "
        f"another gesture while a gesture is performed, per recording. Mean $\\pm$ std over {n} participants.}}",
        r"  \label{tab:stream}", r"\end{table}", ""])

    os.makedirs(args.tex_dir, exist_ok=True)
    for name, txt in (("results_table.tex", table), ("results_stream.tex", stable)):
        with open(os.path.join(args.tex_dir, name), "w") as f:
            f.write(txt)
    print(f"\nwrote {args.tex_dir}/results_table.tex and results_stream.tex")
    print(table)
    print(stable)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--own", default="data/raw")
    ap.add_argument("--participants", default="", help="comma-separated; default: all except TEST")
    ap.add_argument("--ks", default="1,3,5,10")
    ap.add_argument("--episodes", type=int, default=20, help="evaluation episodes per participant")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--train-episodes", type=int, default=200)
    ap.add_argument("--alpha", type=float, default=1.5)
    ap.add_argument("--stream-k", type=int, default=5)
    ap.add_argument("--W", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--init", help="pretrained encoder (e.g. HaGRID) to fine-tune in every fold")
    ap.add_argument("--ce", help="cross-entropy encoder pretrained on public data: adds the linear-probe row")
    ap.add_argument("--arch", choices=["tcn", "gru"], default="tcn", help="encoder architecture (ablation)")
    ap.add_argument("--loss", choices=["proto", "supcon"], default="proto", help="training loss (ablation)")
    ap.add_argument("--rest-every-episode", action="store_true", help="passed to train.py")
    ap.add_argument("--ours-only", action="store_true", help="skip the k-NN / MLP / fixed-alpha baselines (ablations)")
    ap.add_argument("--tag", default="", help="suffix for checkpoint names, e.g. _hagrid")
    ap.add_argument("--out-dir", default="results/lopo")
    ap.add_argument("--tex-dir", default="reports/milestone")
    args = ap.parse_args()
    os.chdir(ROOT)
    device = pick_device(args.device)

    parts = load_participants(args.own, W=args.W, conditions=["normal"])
    pids = [p for p in args.participants.split(",") if p] or sorted(p for p in parts if p != "TEST")
    pids = [p for p in pids if "normal" in parts.get(p, {})]
    if len(pids) < 2:
        sys.exit(f"need at least 2 participants with a normal recording, found {pids}")
    ks = [int(k) for k in args.ks.split(",")]
    os.makedirs(args.out_dir, exist_ok=True)
    ce_enc = load_encoder(args.ce, device)[0] if args.ce else None
    if ce_enc is not None:
        METHODS.insert(2, PROBE)
    print(f"participants: {pids}  device: {device}")

    res = {m: {K: [] for K in ks} for m in METHODS}
    stream = {m: [] for m in METHODS}
    per_participant = {}
    alpha_grid = {}
    data_summary = {}
    for p in pids:
        w = parts[p]["normal"]
        rec = w["recording"]
        data_summary[p] = {"gestures": len(rec["label_names"]) - 2, "minutes": len(rec["labels"]) / rec["fps"] / 60,
                           "windows": int(len(w["X"]))}
        ckpt = os.path.join(args.out_dir, f"proto_without_{p}{args.tag}.pt")
        if not (args.skip_train and os.path.exists(ckpt)):
            train_fold(args, [q for q in pids if q != p], ckpt)
        enc, _ = load_encoder(ckpt, device)

        # embed every window once; prototype classifiers then work on embeddings directly
        w_emb = dict(w, X=embed(enc, w["X"], device))
        ident = nn.Identity()
        makers = {
            "k-NN on keypoints": (lambda: KNNRaw(), w),
            "Per-user MLP": (lambda: PerUserMLP(), w),
            "Prototypical, no threshold": (lambda: PrototypeClassifier(ident, "cpu", None), w_emb),
            FIXED: (lambda: PrototypeClassifier(ident, "cpu", args.alpha), w_emb),
        }
        if args.ours_only:
            makers = {"Prototypical, no threshold": makers["Prototypical, no threshold"]}
        if ce_enc is not None:
            makers[PROBE] = (lambda: LinearProbe(ident), dict(w, X=embed(ce_enc, w["X"], device)))
        per_participant[p] = {}
        for m, (make, ww) in makers.items():
            per_participant[p][m] = {}
            for K in ks:
                r = evaluate_method(make, {p: {"normal": ww}}, K, args.episodes, seed=args.seed)
                if r:
                    res[m][K].append(r["f1"])
                    per_participant[p][m][K] = {"f1": r["f1"], "acc": r["acc"]}
            print(f"{p}  {m:<30} " + "  ".join(
                f"K={K}: {per_participant[p][m][K]['f1']:.3f}" if K in per_participant[p][m] else f"K={K}: n/a"
                for K in ks), flush=True)
        # ours: alpha is chosen per K on the OTHER participants (nested LOPO), so evaluate the grid here
        alpha_grid[p] = {K: {} for K in ks}
        for K in ks:
            for a in ALPHA_GRID:
                r = evaluate_method(lambda: PrototypeClassifier(ident, "cpu", a), {p: {"normal": w_emb}}, K,
                                    args.episodes, seed=args.seed)
                alpha_grid[p][K][a] = r["f1"] if r else None

        # streaming replay needs raw windows (stride 1), so use the real encoder here
        stream_makers = {
            "k-NN on keypoints": lambda: KNNRaw(),
            "Per-user MLP": lambda: PerUserMLP(),
            "Prototypical, no threshold": lambda: PrototypeClassifier(enc, device, None),
            OURS: lambda: PrototypeClassifier(enc, device, default_alpha(args.stream_k)),
        }
        if args.ours_only:
            stream_makers = {OURS: stream_makers[OURS]}
        for m, make in stream_makers.items():
            r = stream_eval(make, w, rec, args.stream_k, args.W, seed=args.seed)
            if r:
                stream[m].append(r)
                print(f"{p}  {m:<30} stream: {r['false_triggers_per_min']:.2f} false triggers/min, "
                      f"hit rate {r['rep_hit_rate']:.2f}", flush=True)

    # nested selection: for each held-out p, the alpha that is best on average over the others
    chosen = {}
    for p in pids:
        chosen[p] = {}
        for K in ks:
            ok = [a for a in ALPHA_GRID if all(alpha_grid[q][K][a] is not None for q in pids)]
            a = max(ok, key=lambda a: np.mean([alpha_grid[q][K][a] for q in pids if q != p] or [0]))
            chosen[p][K] = a
            res[OURS][K].append(alpha_grid[p][K][a])
            per_participant[p][OURS] = per_participant[p].get(OURS, {})
            per_participant[p][OURS][K] = {"f1": alpha_grid[p][K][a], "alpha": a}
    for K in ks:
        print(f"K={K}: alpha chosen per fold {[chosen[p][K] for p in pids]}")

    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump({"args": vars(args), "participants": pids, "data": data_summary,
                   "per_participant": per_participant, "stream": stream,
                   "alpha_grid": {p: {K: {str(a): v for a, v in g.items()} for K, g in alpha_grid[p].items()}
                                  for p in pids}, "alpha_chosen": chosen,
                   "summary": {m: {K: [float(np.mean(v)), float(np.std(v))] for K, v in res[m].items() if v}
                               for m in METHODS}}, f, indent=1, default=float)
    tot_min = sum(d["minutes"] for d in data_summary.values())
    print(f"\n{len(pids)} participants, {tot_min:.1f} min, "
          f"{sum(d['windows'] for d in data_summary.values())} windows, "
          f"gestures per participant {[d['gestures'] for d in data_summary.values()]}")
    write_tables(res, stream, pids, ks, args)


if __name__ == "__main__":
    main()
