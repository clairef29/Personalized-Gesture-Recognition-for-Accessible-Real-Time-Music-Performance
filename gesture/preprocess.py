"""Keypoint normalization and sliding windows.

Conventions
-----------
Raw keypoints are MediaPipe image coordinates, shape (T, 21, 3): x, y in [0, 1]
relative to the frame, z relative depth. A frame with no detected hand is all NaN.
Frame labels index into ``label_names`` where index 0 is "rest", 1 is "transition"
and 2.. are the participant's own gestures.
"""
import numpy as np

WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 0, 5, 9, 17
REST, TRANSITION = 0, 1
AMBIGUOUS = -1


def normalize_frames(kp, handedness=None, aspect=1.0, dims=2):
    """Wrist origin, palm-size scale, left hands mirrored to the right.

    kp: (T, 21, 3) raw keypoints, NaN rows for missing frames.
    handedness: (T,) +1 right, -1 left (0 or None = leave as is).
    aspect: frame width / height, so x and y are in the same units.
    Returns (T, 21, dims) float32; missing frames stay NaN.
    """
    kp = np.array(kp, dtype=np.float32, copy=True)
    kp[..., 0] *= aspect
    kp = kp - kp[:, WRIST:WRIST + 1, :]
    if handedness is not None:
        left = np.asarray(handedness) < 0
        kp[left, :, 0] *= -1
    scale = np.linalg.norm(kp[:, MIDDLE_MCP, :2], axis=-1)
    scale = np.where(scale > 1e-6, scale, np.nan)
    kp = kp / scale[:, None, None]
    return kp[..., :dims]


def fill_missing(x):
    """Forward- then backward-fill NaN frames. x: (T, 21, d). Returns (filled, missing_mask)."""
    x = x.copy()
    missing = np.isnan(x).reshape(len(x), -1).any(axis=1)
    if missing.all():
        return x, missing
    idx = np.where(~missing, np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)
    first = np.argmax(~missing)
    idx[:first] = first
    return x[idx], missing


def frame_class(labels):
    """Map frame labels to classification targets: 0 = no gesture, k >= 1 = gesture k.

    Gesture label_names index g >= 2 becomes class g - 1.
    """
    labels = np.asarray(labels)
    return np.where(labels >= 2, labels - 1, 0)


def make_windows(x, labels, rep, W=16, stride=2, purity=0.8, max_missing=0.3):
    """Cut a recording into windows.

    x: (T, 21, d) normalized keypoints (NaN allowed), labels/rep: (T,) ints.
    Returns dict with
      X    (N, W, 21, d) float32
      y    (N,) class: 0 no gesture, k >= 1 gesture, -1 ambiguous (mixed window)
      raw  (N,) majority raw label (0 rest, 1 transition, >= 2 gesture)
      rep  (N,) repetition id of the majority frame
      end  (N,) index of the last frame in the window
      n_dropped  windows discarded for too many missing frames
    """
    xf, missing = fill_missing(x)
    labels = np.asarray(labels)
    rep = np.asarray(rep)
    cls = frame_class(labels)
    out = {k: [] for k in ("X", "y", "raw", "rep", "end")}
    dropped = 0
    for end in range(W - 1, len(x), stride):
        s = slice(end - W + 1, end + 1)
        if missing[s].mean() > max_missing:
            dropped += 1
            continue
        c = cls[s]
        vals, counts = np.unique(c, return_counts=True)
        top = vals[np.argmax(counts)]
        frac = counts.max() / W
        y = top if frac >= purity else AMBIGUOUS
        raw_vals, raw_counts = np.unique(labels[s], return_counts=True)
        maj = raw_vals[np.argmax(raw_counts)]
        rep_maj = np.bincount(rep[s] - rep[s].min()).argmax() + rep[s].min()
        out["X"].append(xf[s])
        out["y"].append(y)
        out["raw"].append(maj)
        out["rep"].append(rep_maj)
        out["end"].append(end)
    d = x.shape[-1]
    res = {
        "X": np.asarray(out["X"], np.float32).reshape(-1, W, 21, d),
        "y": np.asarray(out["y"], np.int64),
        "raw": np.asarray(out["raw"], np.int64),
        "rep": np.asarray(out["rep"], np.int64),
        "end": np.asarray(out["end"], np.int64),
        "n_dropped": dropped,
    }
    return res
