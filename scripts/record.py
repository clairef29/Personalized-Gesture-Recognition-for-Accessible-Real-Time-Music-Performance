"""Guided recording tool. Saves keypoints only (no video).

Example:
  python scripts/record.py --participant P01 --gestures fist,peace,pinch,wave,thumb,point --reps 15
  python scripts/record.py --participant P01 --gestures fist,peace,pinch,wave,thumb,point --reps 8 --condition two_fingers

Protocol (labels are assigned from the prompt timing):
  1. Gesture block, gestures in shuffled order, `reps` times each:
       GET READY  (transition, prep s)  -> PERFORM (gesture, hold s)
       -> RELEASE (transition, 0.5 s)   -> REST (rest, rest s)
  2. Sequence block: gestures back to back with short transitions, no rest.
  3. Free rest block: move naturally (talk, scratch, reach) without doing any gesture.
     This is what we use to count false triggers per minute.

Controls: SPACE start / pause, Q quit (saves what was recorded).
Conditions: normal, two_fingers, wrist_only, reduced_amplitude (simulated motor constraints).
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gesture.realtime import HandTracker, draw_hand  # noqa: E402

CONDITION_HINTS = {
    "normal": "",
    "two_fingers": "Use only thumb + index finger",
    "wrist_only": "Keep fingers still, move only the wrist",
    "reduced_amplitude": "Make every movement as small as possible",
}


def build_schedule(gestures, reps, prep, hold, release, rest, seq_len, free_rest, rng):
    """List of (prompt, label_index, rep_id, duration). label 0 rest, 1 transition, 2+ gesture."""
    sched, rep_id = [], 0
    order = [g for g in range(len(gestures)) for _ in range(reps)]
    rng.shuffle(order)
    for g in order:
        name = gestures[g]
        sched.append((f"GET READY: {name}", 1, rep_id, prep))
        sched.append((f"PERFORM: {name}", g + 2, rep_id, hold))
        sched.append(("RELEASE", 1, rep_id, release))
        rep_id += 1
        sched.append(("REST", 0, rep_id, rest))
        rep_id += 1
    if seq_len:
        sched.append(("REST - sequence next", 0, rep_id, 2.0)); rep_id += 1
        prev = None
        for _ in range(seq_len):
            g = rng.choice([i for i in range(len(gestures)) if i != prev]) if len(gestures) > 1 else 0
            prev = g
            sched.append((f"NEXT: {gestures[g]}", 1, rep_id, 0.6))
            sched.append((f"PERFORM: {gestures[g]}", g + 2, rep_id, hold))
            rep_id += 1
    if free_rest:
        chunk = 2.0  # free rest is cut into 2 s pseudo-repetitions for enrollment / eval splits
        n = int(np.ceil(free_rest / chunk))
        for i in range(n):
            sched.append(("FREE REST: move naturally, NO gestures", 0, rep_id, chunk)); rep_id += 1
    return sched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participant", required=True)
    ap.add_argument("--gestures", required=True, help="comma-separated names, defined by the participant")
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--condition", default="normal", choices=list(CONDITION_HINTS))
    ap.add_argument("--prep", type=float, default=1.0)
    ap.add_argument("--hold", type=float, default=1.5)
    ap.add_argument("--release", type=float, default=0.5)
    ap.add_argument("--rest", type=float, default=1.2)
    ap.add_argument("--seq", type=int, default=12, help="gestures in the back-to-back block (0 = skip)")
    ap.add_argument("--free-rest", type=float, default=60.0, help="seconds of free movement (0 = skip)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    gestures = [g.strip() for g in args.gestures.split(",") if g.strip()]
    rng = np.random.default_rng(args.seed)
    sched = build_schedule(gestures, args.reps, args.prep, args.hold, args.release, args.rest,
                           args.seq, args.free_rest, rng)
    total = sum(s[3] for s in sched)
    print(f"{len(gestures)} gestures x {args.reps} reps, condition={args.condition}: ~{total / 60:.1f} min")

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    tracker = HandTracker()
    kps, hands, ts, labels, reps = [], [], [], [], []
    width = height = None

    step, step_start, running, t0 = 0, None, False, time.perf_counter()
    hint = CONDITION_HINTS[args.condition]
    while step < len(sched):
        ok, frame = cap.read()
        if not ok:
            print("Camera read failed"); break
        now = time.perf_counter()
        height, width = frame.shape[:2]
        kp, hand = tracker.process(frame, (now - t0) * 1000)
        view = cv2.flip(frame, 1)
        draw_hand(view, np.column_stack([1 - kp[:, 0], kp[:, 1:]]) if not np.isnan(kp).any() else kp)

        if running:
            if step_start is None:
                step_start = now
            prompt, lab, rep, dur = sched[step]
            kps.append(kp); hands.append(hand); ts.append(now - t0); labels.append(lab); reps.append(rep)
            frac = (now - step_start) / dur
            if frac >= 1:
                step += 1; step_start = now
            color = (0, 200, 0) if lab >= 2 else (0, 200, 255) if lab == 1 else (200, 200, 200)
            cv2.putText(view, prompt, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
            cv2.rectangle(view, (20, 80), (20 + int(300 * min(frac, 1)), 95), color, -1)
            cv2.putText(view, f"{step}/{len(sched)}", (20, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        else:
            cv2.putText(view, "SPACE to start / resume, Q to quit", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        if hint:
            cv2.putText(view, hint, (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 100), 2)
        if np.isnan(kp).any():
            cv2.putText(view, "NO HAND", (width - 160, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow("record", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            running = not running
            # pausing in the middle of a step restarts that step's timer on resume; drop its partial frames
            if not running and step_start is not None:
                while labels and reps[-1] == sched[step][2] and labels[-1] == sched[step][1]:
                    for lst in (kps, hands, ts, labels, reps):
                        lst.pop()
                step_start = None

    cap.release(); cv2.destroyAllWindows(); tracker.close()
    if not kps:
        print("Nothing recorded."); return
    kps = np.stack(kps)
    ts = np.asarray(ts)
    fps = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 else 0
    os.makedirs(os.path.join(args.out, args.participant), exist_ok=True)
    path = os.path.join(args.out, args.participant, f"{args.condition}_{time.strftime('%Y%m%d_%H%M%S')}.npz")
    np.savez_compressed(
        path, keypoints=kps, handedness=np.asarray(hands, np.int8), t=ts,
        labels=np.asarray(labels, np.int16), rep=np.asarray(reps, np.int32),
        label_names=np.array(["rest", "transition"] + gestures), participant=args.participant,
        condition=args.condition, fps=fps, width=width, height=height, complete=step >= len(sched),
    )
    miss = np.isnan(kps).reshape(len(kps), -1).any(1).mean()
    print(f"Saved {path}: {len(kps)} frames, {fps:.1f} fps, {100 * miss:.1f}% frames without hand")


if __name__ == "__main__":
    main()
