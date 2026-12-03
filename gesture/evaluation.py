"""Episodic few-shot evaluation on held-out participants + streaming false-trigger evaluation."""
import numpy as np
import torch

from .augment import tremor
from .fewshot import split_support_query, macro_f1
from .preprocess import make_windows
from .realtime import Trigger


def evaluate_method(make_clf, participants, K, episodes=20, seed=0, condition="normal",
                    tremor_amp=None):
    """Mean macro-F1 / accuracy over participants and episodes.

    participants: {pid: {condition: windows}} restricted to test participants.
    make_clf: () -> classifier with fit / predict.
    tremor_amp: if set, add synthetic tremor of this amplitude (palm units) to the queries.
    """
    rng = np.random.default_rng(seed)
    per_p = {}
    for pid, conds in participants.items():
        if condition not in conds:
            continue
        w = conds[condition]
        f1s, accs = [], []
        for _ in range(episodes):
            split = split_support_query(w, K, rng)
            if split is None:
                break
            s, q = split
            Xq = w["X"][q]
            if tremor_amp:
                with torch.no_grad():
                    Xq = tremor(torch.as_tensor(Xq), amp=(tremor_amp, tremor_amp)).numpy()
            clf = make_clf().fit(w["X"][s], w["y"][s])
            pred = clf.predict(Xq)
            f1s.append(macro_f1(w["y"][q], pred))
            accs.append(float((pred == w["y"][q]).mean()))
        if f1s:
            per_p[pid] = (float(np.mean(f1s)), float(np.mean(accs)))
    if not per_p:
        return None
    f1 = np.array([v[0] for v in per_p.values()])
    acc = np.array([v[1] for v in per_p.values()])
    return {"f1": float(f1.mean()), "f1_std": float(f1.std()), "acc": float(acc.mean()), "per_participant": per_p}


def stream_eval(make_clf, w, rec, K, W, n_on=3, n_off=3, seed=0, max_frames=None):
    """Replay a recording frame by frame (stride 1) through classifier + hysteresis.

    Enrollment uses K reps per class from the stride-2 windows `w`; the replay only scores
    frames outside those reps. Returns false triggers per minute of rest/transition time and
    the fraction of held-out gesture reps that were correctly triggered.
    """
    rng = np.random.default_rng(seed)
    split = split_support_query(w, K, rng)
    if split is None:
        return None
    s, _ = split
    clf = make_clf().fit(w["X"][s], w["y"][s])
    support_reps = set(np.unique(w["rep"][s]).tolist())

    labels, rep = rec["labels"], rec["rep"]
    if max_frames:
        labels, rep = labels[:max_frames], rep[:max_frames]
    full = make_windows(rec["x"][:len(labels)], labels, rep, W=W, stride=1, purity=0.0, max_missing=1.0)
    pred = clf.predict(full["X"]) if len(full["X"]) else np.array([])
    # frames whose window had too many missing frames would be "no hand" -> no gesture
    pred_by_frame = np.zeros(len(labels), np.int64)
    pred_by_frame[full["end"]] = pred

    trig = Trigger(n_on, n_off)
    false_on, wrong_on, hit_reps = 0, 0, set()
    # first frame of each repetition's gesture phase, to measure how late chords start
    g_start = {}
    for i in np.where(labels >= 2)[0]:
        g_start.setdefault(int(rep[i]), i)
    delays = {}
    for i in range(W - 1, len(labels)):
        for kind, k in trig.update(int(pred_by_frame[i])):
            if kind != "on" or rep[i] in support_reps:
                continue
            if labels[i] >= 2 and labels[i] - 1 == k:
                hit_reps.add(int(rep[i]))
                delays.setdefault(int(rep[i]), i - g_start[int(rep[i])])
            elif labels[i] < 2:
                # an onset during rest/transition; onsets late in a transition that precede the
                # correct gesture are early, not false, and count as a hit for that repetition
                ahead = np.where(labels[i:i + 15] - 1 == k)[0]
                if len(ahead):
                    r_next = int(rep[i + ahead[0]])
                    if r_next not in support_reps:
                        hit_reps.add(r_next)
                        delays.setdefault(r_next, i - g_start.get(r_next, i))
                else:
                    false_on += 1
            else:
                wrong_on += 1  # wrong gesture during another gesture
    held = (rep >= 0) & ~np.isin(rep, list(support_reps))
    fps = rec["fps"] or 30.0
    no_gest_min = np.sum(held & (labels < 2)) / fps / 60
    gesture_reps = set(np.unique(rep[held & (labels >= 2)]).tolist())
    return {
        "false_triggers_per_min": false_on / max(no_gest_min, 1e-9),
        "false_triggers": false_on,
        "wrong_gesture_triggers": wrong_on,
        "rest_minutes": float(no_gest_min),
        "rep_hit_rate": len(hit_reps & gesture_reps) / max(len(gesture_reps), 1),
        # frames from gesture start (prompt + 300 ms reaction) to chord onset, for hit reps
        "onset_delay_ms": float(np.median(list(delays.values())) * 1000 / fps) if delays else None,
    }
