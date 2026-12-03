"""Latency lever without retraining: classify only the most recent m frames of each window (the
older W - m frames are replaced by copies of the oldest kept frame), so a new pose fills the
window sooner. Streaming replay on the seed-0 LOPO checkpoints, K=5.

  python scripts/short_window.py     # writes results/lopo/short_window.json
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from gesture.data import load_participants  # noqa: E402
from gesture.evaluation import stream_eval  # noqa: E402
from gesture.fewshot import PrototypeClassifier, default_alpha  # noqa: E402
from gesture.models import load_encoder  # noqa: E402


def recent(X, m):
    """Keep the last m frames of (N, W, 21, d) windows; pad the start with the oldest kept frame."""
    if m >= X.shape[1]:
        return X
    out = X.copy()
    out[:, :-m] = X[:, -m:-m + 1]
    return out


class Recent(PrototypeClassifier):
    def __init__(self, encoder, device="cpu", alpha=1.5, m=16):
        super().__init__(encoder, device, alpha)
        self.m = m

    def fit(self, X, y):
        return super().fit(recent(X, self.m), y)

    def predict(self, X):
        return super().predict(recent(X, self.m))


def main():
    os.chdir(ROOT)
    parts = load_participants("data/raw", W=16, conditions=["normal"])
    pids = sorted(p for p in parts if p != "TEST" and "normal" in parts[p])
    K, a = 5, default_alpha(5)
    variants = {"m16_on3": (16, 3), "m8_on3": (8, 3), "m4_on3": (4, 3), "m8_on2": (8, 2)}
    res = {}
    for p in pids:
        enc, _ = load_encoder(os.path.join("results/lopo", f"proto_without_{p}.pt"), "cpu")
        w = parts[p]["normal"]
        res[p] = {}
        for v, (m, n_on) in variants.items():
            st = stream_eval(lambda m=m: Recent(enc, "cpu", a, m), w, w["recording"], K, 16, n_on=n_on)
            res[p][v] = {"false_per_min": st["false_triggers_per_min"], "hit": st["rep_hit_rate"],
                         "delay_ms": st["onset_delay_ms"], "wrong": st["wrong_gesture_triggers"]}
            print(p, v, {k: None if x is None else round(float(x), 2) for k, x in res[p][v].items()}, flush=True)
    summary = {v: {k: float(np.mean([res[p][v][k] for p in pids if res[p][v][k] is not None]))
                   for k in res[pids[0]][v]} for v in variants}
    print(json.dumps(summary, indent=1))
    with open("results/lopo/short_window.json", "w") as f:
        json.dump({"K": K, "per_participant": res, "summary": summary}, f, indent=1)


if __name__ == "__main__":
    main()
