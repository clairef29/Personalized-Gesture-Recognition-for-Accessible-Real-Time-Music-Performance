"""Extract MediaPipe keypoints from Jester clips (folders of JPG frames) into training windows.

Meant to run on the AWS instance (CPU-bound: use many cores, --workers = nproc).
  python scripts/extract_keypoints.py --frames /data/jester/20bn-jester-v1 \
      --labels /data/jester/jester-v1-train.csv --out data/jester_train.npz --workers 32 --limit 2000

Jester is 12 fps and ~100 px tall; frames are upscaled before detection and clips are
resampled to --fps (our webcam rate) so windows match our recordings. Run with --limit
first and check the detection rate printed at the end before processing everything.
"""
import argparse
import csv
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

_tracker = None


def _init():
    global _tracker
    from gesture.realtime import HandTracker
    _tracker = HandTracker(video=False, min_conf=0.3)


def _process(job):
    import cv2
    clip_dir, upscale = job
    frames = sorted(glob.glob(os.path.join(clip_dir, "*.jpg")))
    kps, hands, size = [], [], (1, 1)
    for f in frames:
        img = cv2.imread(f)
        if img is None:
            continue
        if upscale != 1:
            img = cv2.resize(img, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
        size = img.shape[1], img.shape[0]
        kp, h = _tracker.process(img)
        kps.append(kp); hands.append(h)
    if not kps:
        return None
    return np.stack(kps), np.asarray(hands), size


def resample(x, src_fps, dst_fps):
    T = len(x)
    n = max(int(round(T * dst_fps / src_fps)), 1)
    t = np.linspace(0, T - 1, n)
    lo = np.floor(t).astype(int); hi = np.minimum(lo + 1, T - 1); w = (t - lo)[:, None, None]
    return x[lo] * (1 - w) + x[hi] * w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True, help="directory with one sub-folder of JPGs per clip")
    ap.add_argument("--labels", required=True, help="Jester csv: id;label")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--src-fps", type=float, default=12.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--upscale", type=float, default=2.0)
    ap.add_argument("--W", type=int, default=16)
    ap.add_argument("--dims", type=int, default=2)
    ap.add_argument("--max-missing", type=float, default=0.3)
    args = ap.parse_args()

    from gesture.preprocess import normalize_frames, fill_missing

    with open(args.labels) as f:
        rows = [r for r in csv.reader(f, delimiter=";") if len(r) >= 2]
    if args.limit:
        rows = rows[:args.limit]
    names = sorted({r[1] for r in rows})
    jobs = [(os.path.join(args.frames, r[0]), args.upscale) for r in rows]

    X, y, n_frames, n_missing, n_clips_ok = [], [], 0, 0, 0
    with Pool(args.workers, initializer=_init) as pool:
        for i, (row, res) in enumerate(zip(rows, pool.imap(_process, jobs, chunksize=8))):
            if i % 500 == 0:
                print(f"{i}/{len(rows)}", flush=True)
            if res is None:
                continue
            kp, hands, (w, h) = res
            miss = np.isnan(kp).reshape(len(kp), -1).any(1)
            n_frames += len(kp); n_missing += miss.sum()
            if miss.mean() > args.max_missing:
                continue
            x = normalize_frames(kp, hands, aspect=w / h, dims=args.dims)
            x, _ = fill_missing(x)
            x = resample(x, args.src_fps, args.fps)
            if len(x) < args.W:
                continue
            n_clips_ok += 1
            for end in range(args.W, len(x) + 1, args.W // 2):
                X.append(x[end - args.W:end]); y.append(names.index(row[1]))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, X=np.asarray(X, np.float32), y=np.asarray(y), names=np.array(names))
    print(f"frames without hand: {100 * n_missing / max(n_frames, 1):.1f}%  "
          f"clips kept: {n_clips_ok}/{len(rows)}  windows: {len(X)} -> {args.out}")


if __name__ == "__main__":
    main()
