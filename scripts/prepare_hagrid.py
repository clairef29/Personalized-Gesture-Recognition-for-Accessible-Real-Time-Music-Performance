"""Cache HaGRID hand landmarks (already included in the annotation JSONs) to one .npz.

Download only the annotations (not the images) from https://github.com/hukenovs/hagrid
and unzip them, then:
  python scripts/prepare_hagrid.py --ann path/to/annotations --out data/hagrid.npz --max-per-class 20000
"""
import argparse
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gesture.data import parse_hagrid_annotations  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--out", default="data/hagrid.npz")
    ap.add_argument("--max-per-class", type=int, default=None)
    ap.add_argument("--splits", default="train", help="annotation subfolders to read (train,val,test)")
    args = ap.parse_args()
    poses, labels, hands, aspects, users = parse_hagrid_annotations(args.ann, args.max_per_class,
                                                                    tuple(args.splits.split(",")))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, poses=poses, labels=labels, handedness=hands, aspect=aspects, users=users)
    print("aspect ratios:", {round(float(a), 3): int(n) for a, n in zip(*np.unique(aspects, return_counts=True))})
    print("handedness (-1 left, 0 unknown, 1 right):", dict(zip(*np.unique(hands, return_counts=True))))
    print(f"{len(poses)} hands with landmarks, {len(set(labels))} classes -> {args.out}")
    for k, v in sorted(Counter(labels.tolist()).items()):
        print(f"  {k:<20} {v}")


if __name__ == "__main__":
    main()
