"""Error analysis of our method (K=5) on the LOPO checkpoints in results/lopo.

For every held-out participant:
  - window confusion matrix over K-shot episodes (support and query from different reps);
  - streaming replay with every false trigger attributed to a phase (prompted rest,
    transition, free movement) and to the gesture that fired;
  - per gesture, the distance from its prototype to the "no gesture" prototype, to test
    whether gestures close to the rest posture cause the misses and false triggers.

  python scripts/errors.py      # writes results/lopo/errors.json
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from gesture.data import load_participants  # noqa: E402
from gesture.evaluation import split_support_query  # noqa: E402
from gesture.fewshot import PrototypeClassifier, default_alpha, embed  # noqa: E402
from gesture.models import load_encoder  # noqa: E402
from gesture.preprocess import make_windows  # noqa: E402
from gesture.realtime import Trigger  # noqa: E402


def window_confusion(w_emb, K, alpha, episodes, seed):
    rng = np.random.default_rng(seed)
    G = int(w_emb["y"].max())
    cm = np.zeros((G + 1, G + 1), np.int64)
    rest_dist = []  # per episode: distance of each gesture prototype to the rest prototype / rest tau
    for _ in range(episodes):
        split = split_support_query(w_emb, K, rng)
        if split is None:
            break
        s, q = split
        clf = PrototypeClassifier(None, "cpu", alpha)
        clf.fit = _fit_on_embeddings.__get__(clf)
        clf.fit(w_emb["X"][s], w_emb["y"][s])
        d = np.linalg.norm(w_emb["X"][q][:, None] - clf.protos[None], axis=-1)
        k = d.argmin(1)
        pred = clf.classes[k]
        if alpha is not None:
            pred = np.where(d[np.arange(len(d)), k] > alpha * clf.tau[k], 0, pred)
        np.add.at(cm, (w_emb["y"][q], pred), 1)
        r = clf.protos[clf.classes == 0][0]
        rest_dist.append([np.linalg.norm(clf.protos[clf.classes == g][0] - r) for g in range(1, G + 1)])
    return cm, np.mean(rest_dist, 0)


def _fit_on_embeddings(self, e, y):
    self.classes = np.unique(y)
    self.protos = np.stack([e[y == c].mean(0) for c in self.classes])
    d = np.linalg.norm(e - self.protos[np.searchsorted(self.classes, y)], axis=1)
    self.tau = np.array([np.percentile(d[y == c], 95) + 1e-6 for c in self.classes])
    return self


def stream_attribution(enc, w, rec, K, W, alpha, seed, n_on=3, n_off=3):
    """Same replay as evaluation.stream_eval, but records where each false trigger happens."""
    rng = np.random.default_rng(seed)
    s, _ = split_support_query(w, K, rng)
    clf = PrototypeClassifier(enc, "cpu", alpha).fit(w["X"][s], w["y"][s])
    support_reps = set(np.unique(w["rep"][s]).tolist())
    labels, rep = rec["labels"], rec["rep"]
    full = make_windows(rec["x"], labels, rep, W=W, stride=1, purity=0.0, max_missing=1.0)
    pred_by_frame = np.zeros(len(labels), np.int64)
    pred_by_frame[full["end"]] = clf.predict(full["X"])
    last_gesture = int(np.where(labels >= 2)[0].max())
    trig = Trigger(n_on, n_off)
    events = []
    for i in range(W - 1, len(labels)):
        for kind, k in trig.update(int(pred_by_frame[i])):
            if kind != "on" or rep[i] in support_reps or labels[i] >= 2:
                continue
            if len(np.where(labels[i:i + 15] - 1 == k)[0]):
                continue  # early onset of the right gesture, not false
            phase = "free movement" if i > last_gesture else ("transition" if labels[i] == 1 else "rest")
            events.append({"phase": phase, "gesture": int(k)})
    held = (rep >= 0) & ~np.isin(rep, list(support_reps)) & (labels < 2)
    fps = rec["fps"] or 30.0
    minutes = {
        "rest": float(np.sum(held & (labels == 0) & (np.arange(len(labels)) <= last_gesture)) / fps / 60),
        "transition": float(np.sum(held & (labels == 1)) / fps / 60),
        "free movement": float(np.sum(held & (np.arange(len(labels)) > last_gesture)) / fps / 60),
    }
    return events, minutes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--own", default="data/raw")
    ap.add_argument("--ckpt-dir", default="results/lopo")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--W", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/lopo/errors.json")
    args = ap.parse_args()
    os.chdir(ROOT)
    alpha = default_alpha(args.k)
    parts = load_participants(args.own, W=args.W, conditions=["normal"])
    pids = sorted(p for p in parts if p != "TEST" and "normal" in parts[p])

    out, per_gesture = {}, []
    for p in pids:
        w = parts[p]["normal"]
        rec = w["recording"]
        enc, _ = load_encoder(os.path.join(args.ckpt_dir, f"proto_without_{p}.pt"), "cpu")
        w_emb = dict(w, X=embed(enc, w["X"], "cpu"))
        cm, rest_d = window_confusion(w_emb, args.k, alpha, args.episodes, args.seed)
        names = rec["label_names"][2:]
        events, minutes = stream_attribution(enc, w, rec, args.k, args.W, alpha, args.seed)
        g_rows = cm[1:]
        out[p] = {
            "names": names, "confusion": cm.tolist(),
            "gesture_windows": {"correct": float(np.trace(g_rows[:, 1:]) / g_rows.sum()),
                                "other gesture": float((g_rows[:, 1:].sum() - np.trace(g_rows[:, 1:])) / g_rows.sum()),
                                "no gesture": float(g_rows[:, 0].sum() / g_rows.sum())},
            "no_gesture_windows_as_gesture": float(cm[0, 1:].sum() / cm[0].sum()),
            "false_triggers": events, "minutes": minutes, "rest_distance": rest_d.tolist(),
        }
        for g, n in enumerate(names):
            row = cm[g + 1]
            per_gesture.append({
                "participant": p, "gesture": n, "rest_distance": float(rest_d[g]),
                "miss_as_rest": float(row[0] / row.sum()),
                "confused_other": float((row[1:].sum() - row[g + 1]) / row.sum()),
                "false_alarm": float(cm[0, g + 1] / cm[0].sum()),
                "false_triggers": sum(e["gesture"] == g + 1 for e in events),
            })
        print(f"{p}: gesture windows {out[p]['gesture_windows']}, rest->gesture "
              f"{out[p]['no_gesture_windows_as_gesture']:.3f}, false triggers {len(events)} {minutes}", flush=True)

    # does closeness to the rest prototype predict errors? (rank correlation over all gestures,
    # distances standardized within each participant since embedding scales differ per fold)
    z = []
    for p in pids:
        d = np.array([g["rest_distance"] for g in per_gesture if g["participant"] == p])
        z.extend(((d - d.mean()) / (d.std() + 1e-9)).tolist())
    corr = {}
    for key in ("miss_as_rest", "confused_other", "false_alarm", "false_triggers"):
        rho, pv = spearmanr(z, [g[key] for g in per_gesture])
        corr[key] = {"rho": float(rho), "p": float(pv)}
    tot = {ph: sum(sum(e["phase"] == ph for e in out[p]["false_triggers"]) for p in pids)
           for ph in ("rest", "transition", "free movement")}
    mins = {ph: sum(out[p]["minutes"][ph] for p in pids) for ph in tot}
    agg = {k: float(np.mean([out[p]["gesture_windows"][k] for p in pids])) for k in ("correct", "other gesture", "no gesture")}
    summary = {"gesture_windows": agg,
               "no_gesture_windows_as_gesture": float(np.mean([out[p]["no_gesture_windows_as_gesture"] for p in pids])),
               "false_triggers_by_phase": tot, "minutes_by_phase": mins,
               "false_triggers_per_min_by_phase": {ph: tot[ph] / mins[ph] for ph in tot},
               "rest_distance_correlation": corr}
    # share of false triggers caused by the gesture closest to rest, per participant
    share = []
    for p in pids:
        ev = out[p]["false_triggers"]
        if ev:
            closest = int(np.argmin(out[p]["rest_distance"])) + 1
            share.append(sum(e["gesture"] == closest for e in ev) / len(ev))
    summary["false_trigger_share_closest_gesture"] = float(np.mean(share))
    print(json.dumps(summary, indent=1))
    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "participants": out, "per_gesture": per_gesture, "summary": summary}, f, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
