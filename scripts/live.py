"""Live instrument: webcam -> MediaPipe -> personalized gesture -> chord, with latency logging.

Easiest: open the setup window (gesture names, chords, enrollment, transition hold):
  python scripts/live.py
Play with your own gestures (enroll live, then play; sound comes straight from the laptop):
  python scripts/live.py --gestures pizza,five,peace --k 3 --map pizza=C,five=Am,peace=G7
Reuse an enrollment (saved by the command above in results/enroll/, or any record.py file):
  python scripts/live.py --enroll results/enroll/live_XXXX.npz --map pizza=C,five=Am,peace=G7
Add the second hand as a voicing modifier (fist = single note, 1 finger = power chord,
2 = major, 3 = minor, 4 = dominant 7, 5 = minor 7; no second hand = the mapped chord):
  python scripts/live.py --enroll ... --modifier --main-side right
Rule-based finger counting (no learning), for testing the pipeline and its latency:
  python scripts/live.py --mode rules

Chord names: C, Am, G7, Cmaj7, Dm7, F#dim, Csus4, C5 (power chord), and single notes .C4, .Eb3
(see gesture/music.py). Gestures without a --map entry follow --progression in order.
Output: --out audio (default, built-in synth), --out midi (a MIDI port, e.g. GarageBand via
IAC on macOS or the GS Wavetable synth on Windows), --out none.

Latency printed at exit is software latency per frame: camera read returned -> sound requested.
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gesture.music import AudioOut, VOICINGS, display_name, midi_to_name, parse_chord, parse_map, revoice  # noqa: E402
from gesture.preprocess import fill_missing, normalize_frames  # noqa: E402
from gesture.realtime import (CHORDS, DEFAULT_PROGRESSION, HandTracker, LatencyLog, MidiOut,  # noqa: E402
                              Trigger, draw_hand, now_ms, open_camera)

DEFAULT_CKPT = "checkpoints/proto_all.pt"


def count_fingers(kp):
    """Number of extended fingers from raw keypoints (21, 3)."""
    if kp is None or np.isnan(kp).any():
        return 0
    p = kp[:, :2]
    d = lambda a, b: np.linalg.norm(p[a] - p[b])
    n = sum(d(tip, 0) > 1.15 * d(pip, 0) for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)))
    n += d(4, 17) > 1.2 * d(3, 17)
    return int(n)


ACCENT = (224, 125, 37)  # BGR of #257DE0
PANEL_W = 300


def _text(img, txt, org, scale, color, thick=1):
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_DUPLEX, scale, color, thick, cv2.LINE_AA)


def side_panel(height, rows, active, raw, notes=()):
    """Chord legend to the right of the camera view. rows: [(gesture, chord label)], 1-based
    indices active (sounding) and raw (current per-frame guess)."""
    dark, muted, white = (30, 30, 30), (120, 120, 120), (255, 255, 255)
    p = np.full((height, PANEL_W, 3), 245, np.uint8)
    cv2.line(p, (0, 0), (0, height), (210, 210, 210), 1)
    _text(p, "NOW PLAYING", (20, 34), 0.5, muted)
    _text(p, rows[active - 1][1] if active else "-", (20, 92), 1.9, dark if active else (180, 180, 180), 2)
    _text(p, rows[active - 1][0] if active else "rest", (20, 122), 0.6, muted)
    _text(p, "GESTURES", (20, 168), 0.5, muted)
    y = 182
    step = max(30, min(48, (height - 182 - 50 - 26 * len(notes)) // max(len(rows), 1)))
    for i, (g, c) in enumerate(rows, 1):
        box = (12, y), (PANEL_W - 12, y + step - 8)
        on = i == active
        if on:
            cv2.rectangle(p, *box, ACCENT, -1)
        elif i == raw:
            cv2.rectangle(p, *box, (170, 170, 170), 1)
        mid = y + (step - 8) // 2 + 8
        _text(p, g, (24, mid), 0.65, white if on else dark)
        (tw, _), _ = cv2.getTextSize(c, cv2.FONT_HERSHEY_DUPLEX, 0.8, 2)
        _text(p, c, (PANEL_W - 24 - tw, mid + 1), 0.8, white if on else dark, 2)
        y += step
    for n in notes:
        y += 8
        _text(p, n, (20, y + 16), 0.45, (0, 110, 210))
        y += 18
    _text(p, "Q: quit", (20, height - 18), 0.45, muted)
    return p


def enroll_live(cap, tracker, gestures, K, out_dir="results/enroll", rest_s=10.0):
    """Guided enrollment in the live window: each gesture K times, then rest. Saves a
    record.py-compatible .npz (so it can be reused with --enroll) and returns its path."""
    from record import build_schedule
    sched = build_schedule(gestures, K, 1.0, 1.5, 0.5, 1.2, 0, rest_s, np.random.default_rng(0))
    kps, hands, ts, labels, reps = [], [], [], [], []
    step, step_start, running, t0 = 0, None, False, time.perf_counter()
    width = height = None
    while step < len(sched):
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("camera read failed during enrollment")
        now = time.perf_counter()
        height, width = frame.shape[:2]
        kp, hand = tracker.process(frame, (now - t0) * 1000)
        view = cv2.flip(frame, 1)
        if not np.isnan(kp).any():
            draw_hand(view, np.column_stack([1 - kp[:, 0], kp[:, 1:]]))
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
            cv2.putText(view, f"enrollment {step}/{len(sched)}", (20, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 1)
        else:
            cv2.putText(view, "ENROLLMENT: SPACE to start, Q to quit", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 255, 255), 2)
            cv2.putText(view, "Gestures: " + ", ".join(gestures), (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2)
        cv2.imshow("live", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            sys.exit("enrollment cancelled")
        if key == ord(" ") and not running:
            running = True
    ts = np.asarray(ts)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"live_{time.strftime('%Y%m%d_%H%M%S')}.npz")
    np.savez_compressed(path, keypoints=np.stack(kps), handedness=np.asarray(hands, np.int8), t=ts,
                        labels=np.asarray(labels, np.int16), rep=np.asarray(reps, np.int32),
                        label_names=np.array(["rest", "transition"] + gestures), participant="live",
                        condition="normal", fps=(len(ts) - 1) / (ts[-1] - ts[0]), width=width, height=height,
                        complete=True)
    print(f"enrollment saved to {path} (reuse it with --enroll {path})")
    return path


def fit_from_recording(path, enc, cfg, K, alpha, use_all):
    from gesture.data import load_recording
    from gesture.fewshot import PrototypeClassifier, split_support_query
    from gesture.preprocess import make_windows
    rec = load_recording(path, cfg["dims"])
    w = make_windows(rec["x"], rec["labels"], rec["rep"], W=cfg["W"], stride=cfg.get("stride", 2))
    if use_all:  # live enrollment: every repetition is support; rest from rest frames only
        s = np.where((w["y"] > 0) | ((w["y"] == 0) & (w["raw"] == 0)))[0]
    else:
        split = split_support_query(w, K, np.random.default_rng(0))
        if split is None:
            sys.exit(f"{path} has <= {K} repetitions of some gesture; lower --k")
        s = split[0]
    clf = PrototypeClassifier(enc, alpha=alpha).fit(w["X"][s], w["y"][s])
    return clf, rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["rules", "model"], default="model")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT, help="encoder trained on all participants")
    ap.add_argument("--gestures", help="comma-separated gesture names: enroll them live before playing")
    ap.add_argument("--enroll", help="enrollment recording .npz (live enrollment or record.py)")
    ap.add_argument("--k", type=int, default=3, help="repetitions per gesture")
    ap.add_argument("--alpha", type=float, default=None, help="threshold scale (default: tuned value for --k)")
    ap.add_argument("--n-on", type=int, default=3)
    ap.add_argument("--n-off", type=int, default=3)
    ap.add_argument("--map", default="", help="gesture=Chord pairs, e.g. fist=C,peace=Am,thumb=.E4")
    ap.add_argument("--progression", default=",".join(DEFAULT_PROGRESSION))
    ap.add_argument("--modifier", action="store_true", help="second hand selects the voicing (finger count)")
    ap.add_argument("--main-side", choices=["right", "left"], default="right",
                    help="screen side of the gesture hand when --modifier is on")
    ap.add_argument("--out", choices=["audio", "midi", "none"], default="audio")
    ap.add_argument("--no-midi", action="store_true", help="same as --out none")
    ap.add_argument("--midi-port", default=None)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=0, help="stop automatically after N s (0 = until Q)")
    ap.add_argument("--gui", action="store_true",
                    help="open the setup window (default when neither --gestures nor --enroll is given)")
    ap.add_argument("--W", type=int, default=0,
                    help="window length in frames (default: the encoder's); shorter reacts faster")
    args = ap.parse_args()
    if args.mode == "model" and (args.gui or not (args.gestures or args.enroll)):
        from live_setup import run_setup
        st = run_setup()
        if st is None:
            sys.exit("setup window closed")
        args.map, args.k, args.n_off = st["map"], st["k"], st["n_off"]
        if "--ckpt" not in sys.argv:
            args.ckpt = st["ckpt"]
        args.modifier = args.modifier or st["modifier"]
        if "--main-side" not in sys.argv:
            args.main_side = st["main_side"]
        args.gestures, args.enroll = (None, st["enroll"]) if st["enroll"] else (",".join(st["gestures"]), None)
        print(f"settings: {args.map}, K={args.k}, hold {args.n_off} frames"
              + (f", enrollment {args.enroll}" if args.enroll else ", new enrollment") + f", model {args.ckpt}"
              + (f", second hand on, gesture hand on the {args.main_side}" if args.modifier else ""))
    if args.no_midi:
        args.out = "none"
    mapping = parse_map(args.map)
    prog = [parse_chord(c) if c not in CHORDS else CHORDS[c] for c in args.progression.split(",")]
    prog_names = args.progression.split(",")

    cap = open_camera(args.camera)
    tracker = HandTracker(num_hands=2 if args.modifier else 1)
    names, hand_fixed, W = ["none"] + [str(i) for i in range(1, 6)], None, 0
    warnings = []
    if args.mode == "model":
        from gesture.models import load_encoder
        if not os.path.exists(args.ckpt):
            sys.exit(f"no encoder at {args.ckpt}. Train one on all participants:\n  python scripts/train.py "
                     f"--own data/raw --train P01,P02,... --loss proto --epochs 20 --out {args.ckpt}")
        enc, cfg = load_encoder(args.ckpt)
        torch.set_num_threads(2)
        if args.W:  # the TCN pools over time, so it accepts shorter windows than it was trained on
            print(f"window: {args.W} frames (encoder trained on {cfg['W']})")
            cfg["W"] = args.W
        W = cfg["W"]
        if args.gestures:
            gestures = [g.strip() for g in args.gestures.split(",") if g.strip()]
            path, use_all = enroll_live(cap, tracker, gestures, args.k), True
        elif args.enroll:
            # a saved live enrollment has exactly K reps per gesture: use them all, as when it was made
            path = args.enroll
            use_all = str(np.load(path)["participant"]) == "live"
        else:
            sys.exit("model mode needs --gestures (live enrollment) or --enroll <recording.npz>")
        from gesture.fewshot import default_alpha
        alpha = args.alpha if args.alpha is not None else default_alpha(args.k)
        clf, rec = fit_from_recording(path, enc, cfg, args.k, alpha, use_all)
        names, hand_fixed = ["none"] + rec["label_names"][2:], rec["hand"]
        print(f"enrolled {len(names) - 1} gestures with K={args.k}: {names[1:]}")
        # gestures whose acceptance regions (radius ~2 tau around each prototype) overlap
        for i in range(len(clf.classes)):
            for j in range(i + 1, len(clf.classes)):
                gi, gj = clf.classes[i], clf.classes[j]
                if gi and gj and np.linalg.norm(clf.protos[i] - clf.protos[j]) < 2 * (clf.tau[i] + clf.tau[j]):
                    warnings.append(f"{names[gi]} / {names[gj]} look alike")
        for w_ in warnings:
            print("WARNING:", w_, "- the model may confuse them; re-enroll or pick more different gestures")
        unknown = set(mapping) - set(names[1:])
        if unknown:
            print(f"WARNING: --map names {sorted(unknown)} are not enrolled gestures {names[1:]}")

    def chord_for(g):
        """(label, notes) of gesture g >= 1."""
        if names[g] in mapping:
            return mapping[names[g]]
        i = (g - 1) % len(prog)
        return prog_names[i], prog[i]

    for g in range(1, len(names)):
        lab, notes = chord_for(g)
        print(f"  {names[g]:<12} -> {lab:<6} {' '.join(midi_to_name(n) for n in notes)}")

    out = AudioOut() if args.out == "audio" else MidiOut(args.midi_port) if args.out == "midi" else None
    trig = Trigger(args.n_on, args.n_off)
    lat = LatencyLog()
    buf = deque(maxlen=64)
    mod_state, mod_cand, mod_count = None, None, 0
    sounding = []
    t_start, n_frames, k = time.perf_counter(), 0, 0
    stop = []  # Ctrl+C in the terminal ends the loop cleanly, like Q in the window
    signal.signal(signal.SIGINT, lambda *_: stop.append(True))
    while not stop:
        ok, frame = cap.read()
        t0 = now_ms()
        if not ok:
            break
        # --- hands: the gesture hand, and optionally the modifier hand (assigned by screen side)
        if args.modifier:
            main_kp = mod_kp = None
            for kp_i, _ in tracker.process_all(frame, t0):
                on_right = (1 - kp_i[0, 0]) > 0.5  # wrist position in the mirrored view
                if on_right == (args.main_side == "right"):
                    main_kp = kp_i
                else:
                    mod_kp = kp_i
            kp = main_kp if main_kp is not None else np.full((21, 3), np.nan, np.float32)
        else:
            kp, _ = tracker.process(frame, t0)
            mod_kp = None
        t1 = now_ms()
        # --- gesture
        if args.mode == "rules":
            k = count_fingers(kp)
        else:
            h, wd = frame.shape[:2]
            buf.append(normalize_frames(kp[None], np.array([hand_fixed]), aspect=wd / h, dims=cfg["dims"])[0])
            k = 0
            if len(buf) >= W:
                x, miss = fill_missing(np.stack(list(buf)[-W:]))
                if miss.mean() <= 0.3:
                    k = int(clf.predict(x[None].astype(np.float32))[0])
        trig.update(k)
        active = trig.active
        # --- modifier: finger count, stable for 3 frames
        m = count_fingers(mod_kp) if mod_kp is not None else None
        if m == mod_cand:
            mod_count += 1
        else:
            mod_cand, mod_count = m, 1
        if mod_count >= 3:
            mod_state = mod_cand
        t2 = now_ms()
        # --- sound: (re)play whenever the gesture or the voicing changes
        target = revoice(chord_for(active)[1], mod_state) if active else []
        if target != sounding:
            if out is not None:
                out.play(target) if target else out.stop()
            sounding = target
        t3 = now_ms()
        lat.add("landmarks", t1 - t0); lat.add("model", t2 - t1); lat.add("frame total", t3 - t0)
        n_frames += 1

        view = cv2.flip(frame, 1)
        for p, col in ((kp, (0, 255, 0)), (mod_kp, (255, 160, 0))):
            if p is not None and not np.isnan(p).any():
                draw_hand(view, np.column_stack([1 - p[:, 0], p[:, 1:]]), col)
        rows = [(names[g], display_name(chord_for(g)[0])) for g in range(1, len(names))]
        if active and mod_state is not None:
            rows[active - 1] = (rows[active - 1][0], f"{midi_to_name(target[0])[:-1]} {VOICINGS[mod_state][0]}")
        notes = [f"modifier hand: {mod_state if mod_state is not None else 'none'}"] if args.modifier else []
        cv2.imshow("live", np.hstack([view, side_panel(view.shape[0], rows, active, k, notes + warnings)]))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        if args.seconds and time.perf_counter() - t_start > args.seconds:
            break

    elapsed = time.perf_counter() - t_start
    cap.release(); cv2.destroyAllWindows(); tracker.close()
    if out:
        out.close()
    print(f"\n{n_frames} frames in {elapsed:.1f} s = {n_frames / max(elapsed, 1e-9):.1f} fps")
    lat.print()
    if args.mode == "model":
        print(f"note: the hysteresis adds {args.n_on} frames (~{1000 * args.n_on / max(n_frames / elapsed, 1):.0f} ms) "
              f"before a note starts, and the window spans {W} frames")


if __name__ == "__main__":
    main()
