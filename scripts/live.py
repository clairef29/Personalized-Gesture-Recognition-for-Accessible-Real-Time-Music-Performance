"""Live instrument: webcam -> MediaPipe -> gesture -> MIDI chord, with latency logging.

Rule-based (no learning, finger count 1-5 -> chord, fist = silence), for pipeline latency:
  python scripts/live.py --mode rules
Learned (enroll from one of your recordings, then play):
  python scripts/live.py --mode model --ckpt checkpoints/proto_ft.pt --enroll data/raw/P01/normal_XXXX.npz --k 5

Latency printed at exit is software latency per frame: camera read returned -> MIDI sent.
It excludes camera exposure/transfer and synth output; measure those once with a
high-speed phone video of hand + screen/audio (see PLAN.md).
"""
import argparse
import os
import signal
import sys
import time
from collections import deque

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gesture.preprocess import normalize_frames, fill_missing  # noqa: E402
from gesture.realtime import (CHORDS, DEFAULT_PROGRESSION, HandTracker, LatencyLog, MidiOut,  # noqa: E402
                              Trigger, draw_hand, now_ms, open_camera)


def count_fingers(kp):
    """Number of extended fingers from raw keypoints (21, 3)."""
    if np.isnan(kp).any():
        return 0
    p = kp[:, :2]
    d = lambda a, b: np.linalg.norm(p[a] - p[b])
    n = sum(d(tip, 0) > 1.15 * d(pip, 0) for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)))
    n += d(4, 17) > 1.2 * d(3, 17)
    return int(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rules", "model"], default="rules")
    ap.add_argument("--ckpt")
    ap.add_argument("--enroll", help="recording .npz used for enrollment (model mode)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=1.5)
    ap.add_argument("--n-on", type=int, default=3)
    ap.add_argument("--n-off", type=int, default=3)
    ap.add_argument("--progression", default=",".join(DEFAULT_PROGRESSION))
    ap.add_argument("--midi-port", default=None)
    ap.add_argument("--no-midi", action="store_true")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=0, help="stop automatically after N s (0 = until Q)")
    args = ap.parse_args()

    names = ["none"] + [str(i) for i in range(1, 6)]
    if args.mode == "model":
        from gesture.data import load_recording
        from gesture.fewshot import PrototypeClassifier, split_support_query
        from gesture.models import load_encoder
        from gesture.preprocess import make_windows
        enc, cfg = load_encoder(args.ckpt)
        torch.set_num_threads(2)
        rec = load_recording(args.enroll, cfg["dims"])
        w = make_windows(rec["x"], rec["labels"], rec["rep"], W=cfg["W"], stride=cfg.get("stride", 2))
        s, _ = split_support_query(w, args.k, np.random.default_rng(0))
        clf = PrototypeClassifier(enc, alpha=args.alpha).fit(w["X"][s], w["y"][s])
        names = ["none"] + rec["label_names"][2:]
        W = cfg["W"]
        print(f"enrolled {len(names) - 1} gestures with K={args.k}: {names[1:]}")
    prog = args.progression.split(",")

    midi = None if args.no_midi else MidiOut(args.midi_port)
    cap = open_camera(args.camera)
    tracker = HandTracker()
    trig = Trigger(args.n_on, args.n_off)
    lat = LatencyLog()
    buf = deque(maxlen=64)
    t_start, n_frames, active = time.perf_counter(), 0, 0
    stop = []  # Ctrl+C in the terminal ends the loop cleanly, like Q in the window
    signal.signal(signal.SIGINT, lambda *_: stop.append(True))
    while not stop:
        ok, frame = cap.read()
        t0 = now_ms()
        if not ok:
            break
        kp, hand = tracker.process(frame, t0)
        t1 = now_ms()
        if args.mode == "rules":
            k = count_fingers(kp)
        else:
            h, wd = frame.shape[:2]
            buf.append(normalize_frames(kp[None], np.array([hand]), aspect=wd / h, dims=cfg["dims"])[0])
            k = 0
            if len(buf) >= W:
                x, miss = fill_missing(np.stack(list(buf)[-W:]))
                if miss.mean() <= 0.3:
                    k = int(clf.predict(x[None].astype(np.float32))[0])
        t2 = now_ms()
        for kind, g in trig.update(k):
            if midi is None:
                continue
            if kind == "on":
                midi.play(CHORDS[prog[(g - 1) % len(prog)]])
            else:
                midi.stop()
        active = trig.active
        t3 = now_ms()
        lat.add("landmarks", t1 - t0); lat.add("model", t2 - t1); lat.add("frame total", t3 - t0)
        n_frames += 1

        view = cv2.flip(frame, 1)
        if not np.isnan(kp).any():
            draw_hand(view, np.column_stack([1 - kp[:, 0], kp[:, 1:]]))
        label = names[active] if active < len(names) else str(active)
        chord = prog[(active - 1) % len(prog)] if active else "-"
        cv2.putText(view, f"{label}  ->  {chord}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        cv2.putText(view, f"raw: {names[k] if k < len(names) else k}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        cv2.imshow("live", view)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        if args.seconds and time.perf_counter() - t_start > args.seconds:
            break

    elapsed = time.perf_counter() - t_start
    cap.release(); cv2.destroyAllWindows(); tracker.close()
    if midi:
        midi.close()
    print(f"\n{n_frames} frames in {elapsed:.1f} s = {n_frames / max(elapsed, 1e-9):.1f} fps")
    lat.print()
    if args.mode == "model":
        print(f"note: the hysteresis adds {args.n_on} frames (~{1000 * args.n_on / max(n_frames / elapsed, 1):.0f} ms) "
              f"before a note starts, and the window spans {W} frames")


if __name__ == "__main__":
    main()
