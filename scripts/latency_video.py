"""Count frames in a slow-motion video of hand + screen to measure end-to-end latency.

Film the real hand and the laptop screen (running scripts/live.py) together at 240 fps, copy
the video to the computer, then:
  python scripts/latency_video.py path/to/video.mp4 --fps 240 --label rules_n3

For each trial, step through the video and mark three frames:
  1  the REAL hand finishes the gesture (fingers fully open)
  2  the hand in the on-screen camera preview finishes it (camera + tracking + display)
  3  the chord name appears on the screen (+ classifier window and hysteresis)
Mark 2 is optional (press 3 without it). After mark 3 the trial is saved and the next starts.

Keys:  d / a   next / previous frame       D / A   +10 / -10 frames
       f / s   +100 / -100 frames          u       undo the last saved trial
       q       quit and print the summary
--fps is the CAPTURE rate (240), even if the file plays back slower: each frame of a slow-motion
video is 1/240 s of real time. Results are appended to results/latency/<label>.csv.
"""
import argparse
import csv
import os

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def summary(trials, fps):
    if not trials:
        print("no trials")
        return
    tot = np.array([(t[2] - t[0]) * 1000 / fps for t in trials])
    print(f"\n{len(trials)} trials, gesture -> chord on screen: median {np.median(tot):.0f} ms, "
          f"mean {tot.mean():.0f} ms, range {tot.min():.0f}-{tot.max():.0f} ms")
    cam = [(t[1] - t[0]) * 1000 / fps for t in trials if t[1] is not None]
    if cam:
        dec = [(t[2] - t[1]) * 1000 / fps for t in trials if t[1] is not None]
        print(f"  gesture -> hand in preview (camera, tracking, display): median {np.median(cam):.0f} ms")
        print(f"  preview -> chord (classifier window + hysteresis):      median {np.median(dec):.0f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--fps", type=float, default=240.0, help="capture frame rate of the slow-motion video")
    ap.add_argument("--label", default="trial", help="name of the setting, e.g. rules_n3 or model_n1")
    ap.add_argument("--width", type=int, default=1100, help="display width in pixels")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0:
        raise SystemExit(f"cannot read {args.video}")
    print(f"{n} frames; file says {cap.get(cv2.CAP_PROP_FPS):.0f} fps, counting at {args.fps:.0f} fps "
          f"(1 frame = {1000 / args.fps:.2f} ms)")
    out_dir = os.path.join(ROOT, "results", "latency")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.label}.csv")

    trials, marks, i, cache = [], [None, None], 0, {}

    def frame(j):
        if j not in cache:
            cap.set(cv2.CAP_PROP_POS_FRAMES, j)
            ok, f = cap.read()
            if not ok:
                f = np.zeros((480, 640, 3), np.uint8)
            s = args.width / f.shape[1]
            cache[j] = cv2.resize(f, None, fx=s, fy=s)
            if len(cache) > 300:
                cache.pop(next(iter(cache)))
        return cache[j].copy()

    while True:
        v = frame(i)
        m1 = "-" if marks[0] is None else marks[0]
        m2 = "-" if marks[1] is None else marks[1]
        lines = [f"frame {i}/{n - 1}   trial {len(trials) + 1}   marks: 1={m1} 2={m2}",
                 "1 real hand done | 2 preview hand done | 3 chord on screen",
                 "d/a +-1  D/A +-10  f/s +-100  u undo  q quit"]
        for r, t in enumerate(lines):
            cv2.putText(v, t, (10, 30 + 28 * r), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(v, t, (10, 30 + 28 * r), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("latency", v)
        key = cv2.waitKey(0) & 0xFF
        step = {ord("d"): 1, ord("a"): -1, ord("D"): 10, ord("A"): -10, ord("f"): 100, ord("s"): -100}
        if key in step:
            i = int(np.clip(i + step[key], 0, n - 1))
        elif key == ord("1"):
            marks = [i, None]
        elif key == ord("2") and marks[0] is not None:
            marks[1] = i
        elif key == ord("3") and marks[0] is not None:
            t = (marks[0], marks[1], i)
            trials.append(t)
            ms = (t[2] - t[0]) * 1000 / args.fps
            print(f"trial {len(trials)}: frames {t}, gesture -> chord {ms:.0f} ms")
            marks = [None, None]
        elif key == ord("u") and trials:
            print(f"removed trial {len(trials)}")
            trials.pop()
        elif key == ord("q") or key == 27:
            break
    cv2.destroyAllWindows()

    if trials:
        new = not os.path.exists(out_path)
        with open(out_path, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["video", "fps", "f_real", "f_preview", "f_chord", "total_ms"])
            for t in trials:
                w.writerow([os.path.basename(args.video), args.fps, t[0], "" if t[1] is None else t[1], t[2],
                            round((t[2] - t[0]) * 1000 / args.fps, 1)])
        print(f"saved to {out_path}")
    summary(trials, args.fps)


if __name__ == "__main__":
    main()
