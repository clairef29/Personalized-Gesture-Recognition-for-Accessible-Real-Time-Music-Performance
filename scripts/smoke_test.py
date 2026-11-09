"""End-to-end check on synthetic data (no webcam needed): fake recordings in the exact
format of scripts/record.py + a fake HaGRID cache, then pretrain, fine-tune, evaluate.

  python scripts/smoke_test.py            (writes to data/synthetic, checkpoints/synthetic)
Numbers are meaningless; this only verifies that every stage runs.
"""
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from scripts.record import build_schedule  # noqa: E402


def fake_recording(path, pid, gestures, reps, rng, condition="normal", fps=30.0):
    base = rng.normal(0, 0.05, (21, 3)) + np.array([0.5, 0.6, 0.0])
    base[:, 1] -= np.linspace(0, 0.25, 21)  # fingers above the wrist
    protos = [base + rng.normal(0, 0.03, (21, 3)) for _ in gestures]
    motion = [rng.normal(0, 0.01, (21, 3)) for _ in gestures]  # dynamic component
    sched = build_schedule(gestures, reps, 1.0, 1.5, 0.5, 1.2, 6, 20.0, rng)
    kps, labels, reps_, cur = [], [], [], base.copy()
    for _, lab, rep, dur in sched:
        n = int(dur * fps)
        for i in range(n):
            if lab >= 2:
                g = lab - 2
                target = protos[g] + motion[g] * np.sin(2 * np.pi * i / fps * 2)
            elif lab == 0:
                target = base + rng.normal(0, 0.01, (21, 3))
            else:
                target = cur
            cur = 0.7 * cur + 0.3 * target
            kp = cur + rng.normal(0, 0.003, (21, 3))
            if rng.random() < 0.02:
                kp = np.full((21, 3), np.nan)
            kps.append(kp); labels.append(lab); reps_.append(rep)
    T = len(kps)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, keypoints=np.asarray(kps, np.float32), handedness=np.ones(T, np.int8),
                        t=np.arange(T) / fps, labels=np.asarray(labels, np.int16), rep=np.asarray(reps_, np.int32),
                        label_names=np.array(["rest", "transition"] + gestures), participant=pid,
                        condition=condition, fps=fps, width=640, height=480, complete=True)


def run(*cmd):
    print("\n$ python " + " ".join(cmd), flush=True)
    subprocess.run([sys.executable, *cmd], check=True, cwd=ROOT)


def main():
    rng = np.random.default_rng(0)
    raw = os.path.join(ROOT, "data", "synthetic", "raw")
    for i in range(5):
        pid = f"S{i:02d}"
        gestures = [f"g{j}" for j in range(5)]
        fake_recording(os.path.join(raw, pid, "normal_0.npz"), pid, gestures, 12, rng)
        fake_recording(os.path.join(raw, pid, "two_fingers_0.npz"), pid, gestures, 7, rng, "two_fingers")
    # fake HaGRID-like static cache
    poses = rng.normal(0, 0.05, (18, 21, 2))[np.repeat(np.arange(18), 200)] + rng.normal(0, 0.01, (3600, 21, 2))
    poses[:, :, 1] -= np.linspace(0, 0.25, 21)
    np.savez_compressed(os.path.join(ROOT, "data", "synthetic", "hagrid.npz"), poses=poses + 0.5,
                        labels=np.repeat([f"c{i}" for i in range(18)], 200), handedness=np.ones(3600, np.int8))
    ck = "checkpoints/synthetic"
    run("scripts/train.py", "--static", "data/synthetic/hagrid.npz", "--loss", "proto", "--epochs", "2",
        "--episodes", "20", "--out", f"{ck}/proto_pre.pt")
    run("scripts/train.py", "--static", "data/synthetic/hagrid.npz", "--loss", "ce", "--epochs", "2",
        "--episodes", "20", "--out", f"{ck}/ce_pre.pt")
    run("scripts/train.py", "--own", "data/synthetic/raw", "--train", "S00,S01,S02", "--val", "S03",
        "--init", f"{ck}/proto_pre.pt", "--loss", "proto", "--epochs", "2", "--episodes", "20",
        "--out", f"{ck}/proto_ft.pt")
    run("scripts/train.py", "--own", "data/synthetic/raw", "--train", "S00,S01,S02", "--loss", "supcon",
        "--epochs", "1", "--episodes", "10", "--out", f"{ck}/supcon.pt")
    run("scripts/evaluate.py", "--own", "data/synthetic/raw", "--test", "S04", "--proto", f"{ck}/proto_ft.pt",
        "--ce", f"{ck}/ce_pre.pt", "--supcon", f"{ck}/supcon.pt", "--ks", "1,3,5", "--episodes", "3",
        "--robustness", "--stream", "--out", "results/synthetic_eval.json")
    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
