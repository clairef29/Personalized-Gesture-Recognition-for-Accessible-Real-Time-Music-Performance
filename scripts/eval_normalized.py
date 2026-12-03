"""Re-evaluate our method on existing LOPO checkpoints with L2-normalized embeddings.

The SupCon loss is computed on normalized embeddings, so its encoders are evaluated here in the
same space (prototypes, distances and thresholds on the unit sphere), with the same nested
alpha selection and streaming replay as scripts/lopo.py.

  python scripts/eval_normalized.py --tag _supcon --ckpt-dir results/lopo_supcon
"""
import argparse
import json
import os
import sys

import numpy as np
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from gesture.data import load_participants  # noqa: E402
from gesture.evaluation import evaluate_method, stream_eval  # noqa: E402
from gesture.fewshot import PrototypeClassifier, default_alpha, embed  # noqa: E402
from gesture.models import load_encoder, pick_device  # noqa: E402

ALPHA_GRID = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, None]


class Normalized(nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.enc = enc

    def forward(self, x):
        return F.normalize(self.enc(x), dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--own", default="data/raw")
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--ks", default="1,3,5,10")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--stream-k", type=int, default=5)
    ap.add_argument("--W", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    os.chdir(ROOT)
    device = pick_device(args.device)
    parts = load_participants(args.own, W=args.W, conditions=["normal"])
    pids = sorted(p for p in parts if p != "TEST" and "normal" in parts[p])
    ks = [int(k) for k in args.ks.split(",")]
    grid, stream = {}, []
    for p in pids:
        w = parts[p]["normal"]
        enc = Normalized(load_encoder(os.path.join(args.ckpt_dir, f"proto_without_{p}{args.tag}.pt"), device)[0])
        we = dict(w, X=embed(enc, w["X"], device))
        ident = nn.Identity()
        grid[p] = {K: {a: evaluate_method(lambda: PrototypeClassifier(ident, "cpu", a), {p: {"normal": we}}, K,
                                          args.episodes, seed=args.seed)["f1"] for a in ALPHA_GRID} for K in ks}
        stream.append(stream_eval(lambda: PrototypeClassifier(enc, device, default_alpha(args.stream_k)), w,
                                  w["recording"], args.stream_k, args.W, seed=args.seed))
        print(p, {K: round(grid[p][K][default_alpha(K)], 3) for K in ks},
              f"stream {stream[-1]['false_triggers_per_min']:.2f}/min", flush=True)
    res = {K: [] for K in ks}
    for p in pids:
        for K in ks:
            a = max(ALPHA_GRID, key=lambda a: np.mean([grid[q][K][a] for q in pids if q != p]))
            res[K].append(grid[p][K][a])
    out = {"per_K": {K: [float(np.mean(v)), float(np.std(v))] for K, v in res.items()},
           "per_participant_k5": dict(zip(pids, res[5])) if 5 in res else None,
           "stream": stream, "false_triggers_per_min": float(np.mean([s["false_triggers_per_min"] for s in stream])),
           "hit_rate": float(np.mean([s["rep_hit_rate"] for s in stream])),
           "wrong": float(np.mean([s["wrong_gesture_triggers"] for s in stream]))}
    print(json.dumps({k: v for k, v in out.items() if k != "stream"}, indent=1))
    with open(os.path.join(args.ckpt_dir, "results_normalized.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)


if __name__ == "__main__":
    main()
