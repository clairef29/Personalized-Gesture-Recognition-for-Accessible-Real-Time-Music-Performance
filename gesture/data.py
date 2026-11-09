"""Loading our recordings and public datasets."""
import glob
import json
import os
import numpy as np

from .preprocess import normalize_frames, make_windows


# Participants react to the on-screen prompt with a delay, so labels derived from prompt
# timing are early. Shifting them by ~300 ms raised pilot k-NN macro-F1 from 0.52 to 0.60.
LABEL_SHIFT_S = 0.3


def load_recording(path, dims=2, label_shift_s=LABEL_SHIFT_S, fix_handedness=True):
    """Load a recording saved by scripts/record.py and return normalized keypoints + metadata.

    label_shift_s: delay applied to labels and repetition ids (reaction time to the prompt).
    fix_handedness: a recording contains a single hand, so use the majority handedness for
    every frame instead of MediaPipe's per-frame guess (occasional flips would mirror the hand).
    """
    r = np.load(path, allow_pickle=False)
    aspect = float(r["width"]) / float(r["height"])
    hands = r["handedness"].astype(np.int8)
    if fix_handedness and (hands != 0).any():
        hands = np.full_like(hands, 1 if (hands > 0).sum() >= (hands < 0).sum() else -1)
    x = normalize_frames(r["keypoints"], hands, aspect=aspect, dims=dims)
    labels, rep = r["labels"].astype(np.int64), r["rep"].astype(np.int64)
    n = int(round(label_shift_s * (float(r["fps"]) or 30.0)))
    if 0 < n < len(labels):
        labels = np.concatenate([np.full(n, labels[0]), labels[:-n]])
        rep = np.concatenate([np.full(n, rep[0]), rep[:-n]])
    return {
        "x": x,
        "labels": labels,
        "rep": rep,
        "t": r["t"],
        "label_names": [str(s) for s in r["label_names"]],
        "participant": str(r["participant"]),
        "condition": str(r["condition"]),
        "fps": float(r["fps"]),
        "complete": bool(r["complete"]) if "complete" in r.files else True,
        "path": path,
    }


def load_participants(root, dims=2, W=16, stride=2, purity=0.8, conditions=None, include_incomplete=False):
    """Return {participant: {condition: windows_dict}} for every recording under root/<participant>/*.npz.

    Several recordings of the same participant and condition are concatenated; rep ids are
    offset so they stay unique. Gesture classes are matched by name across recordings.
    Recordings stopped before the end of the protocol (Q in record.py) are skipped unless
    include_incomplete is True.
    """
    out = {}
    for path in sorted(glob.glob(os.path.join(root, "*", "*.npz"))):
        rec = load_recording(path, dims)
        if not rec["complete"] and not include_incomplete:
            print(f"skipping incomplete recording {path}")
            continue
        if conditions and rec["condition"] not in conditions:
            continue
        w = make_windows(rec["x"], rec["labels"], rec["rep"], W=W, stride=stride, purity=purity)
        w["label_names"] = rec["label_names"]
        w["recording"] = rec
        p = out.setdefault(rec["participant"], {})
        p.setdefault(rec["condition"], []).append(w)
    for p, conds in out.items():
        for c, ws in conds.items():
            conds[c] = _merge(ws)
    return out


def _merge(ws):
    if len(ws) == 1:
        return ws[0]
    names = ws[0]["label_names"]
    merged = {k: [] for k in ("X", "y", "raw", "rep", "end")}
    offset = 0
    for w in ws:
        # remap this recording's label indices to a shared list of names
        for n in w["label_names"]:
            if n not in names:
                names = names + [n]
        lut = np.array([names.index(n) for n in w["label_names"]])
        raw = lut[w["raw"]]
        y = np.where(w["y"] > 0, lut[np.maximum(w["y"], 1) + 1] - 1, w["y"])
        merged["X"].append(w["X"]); merged["y"].append(y); merged["raw"].append(raw)
        merged["rep"].append(w["rep"] + offset); merged["end"].append(w["end"])
        offset += int(w["rep"].max()) + 1 if len(w["rep"]) else 0
    res = {k: np.concatenate(v) for k, v in merged.items()}
    res["label_names"] = names
    res["n_dropped"] = sum(w["n_dropped"] for w in ws)
    res["recordings"] = [w["recording"] for w in ws]
    return res


# ---------------------------------------------------------------------------
# HaGRID: annotations already contain MediaPipe hand landmarks, so no image processing
# is needed. Run scripts/prepare_hagrid.py once to cache them to an .npz.

def parse_hagrid_annotations(ann_dir, max_per_class=None):
    """Return poses (N, 21, 2) in image-normalized coords, class names (N,), handedness (N,)."""
    poses, labels, hands = [], [], []
    for path in sorted(glob.glob(os.path.join(ann_dir, "**", "*.json"), recursive=True)):
        with open(path) as f:
            ann = json.load(f)
        counts = {}
        for item in ann.values():
            lms = item.get("landmarks") or item.get("hand_landmarks") or []
            labs = item.get("labels", [])
            for lab, lm in zip(labs, lms):
                if not lm or len(lm) != 21:
                    continue
                if max_per_class and counts.get(lab, 0) >= max_per_class:
                    continue
                counts[lab] = counts.get(lab, 0) + 1
                poses.append(np.asarray(lm, np.float32)[:, :2])
                labels.append(lab)
                lead = item.get("leading_hand", "right")
                hands.append(-1 if lead == "left" and lab != "no_gesture" else 1)
    return np.stack(poses), np.asarray(labels), np.asarray(hands, np.int8)


def load_static_npz(path, dims=2):
    """Load a cached static-pose dataset (HaGRID) and normalize it."""
    d = np.load(path)
    poses = d["poses"]
    if poses.shape[-1] < 3:
        poses = np.concatenate([poses, np.zeros_like(poses[..., :1])], -1)
    x = normalize_frames(poses, d["handedness"], dims=dims)
    ok = ~np.isnan(x).reshape(len(x), -1).any(1)
    names = sorted(set(d["labels"].tolist()))
    y = np.array([names.index(s) for s in d["labels"]])
    return x[ok], y[ok], names


def load_dynamic_npz(path):
    """Load a cached dynamic dataset (e.g. Jester keypoints from scripts/extract_keypoints.py).

    Expected keys: X (N, W, 21, d) normalized windows, y (N,), names.
    """
    d = np.load(path, allow_pickle=False)
    return d["X"].astype(np.float32), d["y"], [str(s) for s in d["names"]]
