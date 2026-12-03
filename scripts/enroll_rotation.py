"""Does adding rotated copies of the enrollment windows make the live instrument robust to hand
orientation, without hurting false triggers? Evaluated on the seed-0 LOPO checkpoints.

For each held-out participant and K: window macro-F1 on normal queries and on queries rotated
by a random angle in [-max, max] about the wrist, and the K-shot streaming replay.

  python scripts/enroll_rotation.py     # writes results/lopo/enroll_rotation.json
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from gesture.data import load_participants  # noqa: E402
from gesture.evaluation import stream_eval  # noqa: E402
from gesture.fewshot import PrototypeClassifier, default_alpha, macro_f1, split_support_query  # noqa: E402
from gesture.models import load_encoder  # noqa: E402


def rotate(X, deg):
    """Rotate normalized keypoint windows (N, W, 21, d) about the wrist; deg scalar or (N,)."""
    th = np.radians(np.broadcast_to(np.asarray(deg, np.float32), (len(X),)))
    c, s = np.cos(th)[:, None, None], np.sin(th)[:, None, None]
    out = X.copy()
    x, y = X[..., 0], X[..., 1]
    out[..., 0], out[..., 1] = c * x - s * y, s * x + c * y
    return out


class RotatedEnrollment(PrototypeClassifier):
    """Prototype classifier whose support set also contains rotated copies of every window."""

    def __init__(self, encoder, device="cpu", alpha=1.5, angles=(-30, -15, 15, 30)):
        super().__init__(encoder, device, alpha)
        self.angles = angles

    def fit(self, X, y):
        Xa = np.concatenate([X] + [rotate(X, a) for a in self.angles])
        return super().fit(Xa, np.tile(y, len(self.angles) + 1))


def window_f1(make, w, K, episodes, seed, rot_max):
    rng = np.random.default_rng(seed)
    f1 = []
    for _ in range(episodes):
        split = split_support_query(w, K, rng)
        if split is None:
            break
        s, q = split
        Xq = w["X"][q]
        if rot_max:
            Xq = rotate(Xq, rng.uniform(-rot_max, rot_max, len(Xq)))
        f1.append(macro_f1(w["y"][q], make().fit(w["X"][s], w["y"][s]).predict(Xq)))
    return float(np.mean(f1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="results/lopo")
    ap.add_argument("--ks", default="3,5")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--rot-max", type=float, default=35.0)
    ap.add_argument("--out", default="results/lopo/enroll_rotation.json")
    args = ap.parse_args()
    os.chdir(ROOT)
    parts = load_participants("data/raw", W=16, conditions=["normal"])
    pids = sorted(p for p in parts if p != "TEST" and "normal" in parts[p])
    variants = {"base": (), "rot15": (-15, 15), "rot30": (-30, -15, 15, 30)}
    res = {}
    for p in pids:
        enc, _ = load_encoder(os.path.join(args.ckpt_dir, f"proto_without_{p}.pt"), "cpu")
        w = parts[p]["normal"]
        res[p] = {}
        for K in map(int, args.ks.split(",")):
            a = default_alpha(K)
            for v, ang in variants.items():
                make = (lambda: PrototypeClassifier(enc, "cpu", a)) if not ang else \
                    (lambda ang=ang: RotatedEnrollment(enc, "cpu", a, ang))
                st = stream_eval(make, w, w["recording"], K, 16)
                res[p][f"{v}_K{K}"] = {
                    "f1": window_f1(make, w, K, args.episodes, 0, 0),
                    "f1_rotated": window_f1(make, w, K, args.episodes, 0, args.rot_max),
                    "false_per_min": st["false_triggers_per_min"], "hit": st["rep_hit_rate"],
                }
                print(p, K, v, {k: round(x, 3) for k, x in res[p][f"{v}_K{K}"].items()}, flush=True)
    summary = {key: {m: float(np.mean([res[p][key][m] for p in pids])) for m in res[pids[0]][key]}
               for key in res[pids[0]]}
    print(json.dumps(summary, indent=1))
    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "per_participant": res, "summary": summary}, f, indent=1)


if __name__ == "__main__":
    main()
