"""Train the gesture encoder episodically.

Pretrain on public data (static HaGRID poses and/or dynamic Jester windows):
  python scripts/train.py --static data/hagrid.npz --loss proto --out checkpoints/proto_pre.pt
Fine-tune on our participants (train split) from a pretrained checkpoint:
  python scripts/train.py --own data/raw --train P01,P02,P03 --val P04 --init checkpoints/proto_pre.pt \
      --loss proto --out checkpoints/proto_ft.pt
Cross-entropy classifier for the "pretrained + fine-tuned" baseline (public data only):
  python scripts/train.py --static data/hagrid.npz --loss ce --out checkpoints/ce_pre.pt
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gesture.augment import augment, static_to_window  # noqa: E402
from gesture.data import load_participants, load_static_npz, load_dynamic_npz  # noqa: E402
from gesture.evaluation import evaluate_method  # noqa: E402
from gesture.fewshot import PrototypeClassifier, prototypical_loss, supcon_loss  # noqa: E402
from gesture.models import build_encoder, load_encoder, pick_device, save_encoder  # noqa: E402


class Pool:
    """A labeled set of samples we can draw episodes from."""

    def __init__(self, X, y, static, name):
        self.X, self.y, self.static, self.name = X, y, static, name
        self.by_class = {c: np.where(y == c)[0] for c in np.unique(y) if c >= 0}

    def episode(self, n_way, n_per_class, rng, keep_rest=False):
        ok = [c for c, idx in self.by_class.items() if len(idx) >= 2]
        cls = rng.choice(ok, min(n_way, len(ok)), replace=False)
        if keep_rest and 0 in ok and 0 not in cls:  # "no gesture" in every episode
            cls[rng.integers(len(cls))] = 0
        idx, lab = [], []
        for c in cls:
            pick = rng.choice(self.by_class[c], n_per_class, replace=len(self.by_class[c]) < n_per_class)
            idx.append(pick); lab += [c] * n_per_class
        return self.X[np.concatenate(idx)], np.array(lab)


def to_windows(X, static, W, device):
    x = torch.as_tensor(X, device=device)
    return static_to_window(x, W) if static else x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--static", help="cached static poses .npz (HaGRID)")
    ap.add_argument("--dynamic", help="cached dynamic windows .npz (Jester)")
    ap.add_argument("--own", help="root of our recordings (data/raw)")
    ap.add_argument("--train", default="", help="comma-separated training participants")
    ap.add_argument("--val", default="", help="comma-separated validation participants")
    ap.add_argument("--init", help="checkpoint to fine-tune from")
    ap.add_argument("--loss", choices=["proto", "supcon", "ce"], default="proto")
    ap.add_argument("--arch", choices=["tcn", "gru"], default="tcn")
    ap.add_argument("--dims", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--emb", type=int, default=64)
    ap.add_argument("--W", type=int, default=16)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--way", type=int, default=6)
    ap.add_argument("--shot", type=int, default=5)
    ap.add_argument("--query", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=200, help="episodes per epoch")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--strong-tremor", action="store_true")
    ap.add_argument("--rest-every-episode", action="store_true",
                    help='always include the "no gesture" class in episodes from our recordings')
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto (cuda > mps > cpu), cuda, mps or cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = pick_device(args.device)
    print(f"device: {device}")

    pools = []
    n_classes_ce = None
    if args.static:
        X, y, names = load_static_npz(args.static, args.dims)
        pools.append(Pool(X, y, True, "static")); n_classes_ce = len(names)
        print(f"static: {len(X)} poses, {len(names)} classes")
    if args.dynamic:
        X, y, names = load_dynamic_npz(args.dynamic)
        off = n_classes_ce or 0
        pools.append(Pool(X, y + off, False, "dynamic")); n_classes_ce = off + len(names)
        print(f"dynamic: {len(X)} windows, {len(names)} classes")
    val = {}
    if args.own:
        parts = load_participants(args.own, args.dims, args.W, args.stride)
        for p in [p for p in args.train.split(",") if p]:
            for c, w in parts[p].items():
                pools.append(Pool(w["X"], w["y"], False, f"{p}/{c}"))
        val = {p: parts[p] for p in args.val.split(",") if p}
        print(f"own: train {args.train or '-'}  val {args.val or '-'}")
    if not pools:
        ap.error("no training data")
    if args.loss == "ce" and any(not p.name in ("static", "dynamic") for p in pools):
        ap.error("--loss ce is the public-data baseline; do not pass --own")

    if args.init:
        enc, cfg = load_encoder(args.init, device)
        enc.train()
    else:
        cfg = dict(arch=args.arch, dims=args.dims, hidden=args.hidden, emb=args.emb, W=args.W)
        enc = build_encoder(args.arch, dims=args.dims, hidden=args.hidden, emb=args.emb).to(device)
    cfg.update(loss=args.loss, stride=args.stride)
    head = nn.Linear(cfg["emb"], n_classes_ce).to(device) if args.loss == "ce" else None
    params = list(enc.parameters()) + (list(head.parameters()) if head else [])
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    print(f"encoder params: {sum(p.numel() for p in enc.parameters()):,}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    history, best = [], -1.0
    for epoch in range(args.epochs):
        enc.train()
        t0, losses, accs = time.time(), [], []
        for _ in range(args.episodes):
            pool = pools[rng.integers(len(pools))]
            per = args.shot + args.query
            X, y = pool.episode(args.way, per, rng, keep_rest=args.rest_every_episode and not pool.static)
            x = augment(to_windows(X, pool.static, cfg["W"], device), args.strong_tremor)
            yt = torch.as_tensor(y, device=device)
            emb = enc(x)
            if args.loss == "proto":
                # first `shot` of each class -> support, rest -> query
                pos = torch.arange(len(y), device=device) % per
                s = pos < args.shot
                loss, acc = prototypical_loss(emb[s], yt[s], emb[~s], yt[~s])
                accs.append(acc.item())
            elif args.loss == "supcon":
                loss = supcon_loss(emb, yt)
            else:
                logits = head(emb)
                loss = nn.functional.cross_entropy(logits, yt)
                accs.append((logits.argmax(1) == yt).float().mean().item())
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            losses.append(loss.item())
        sched.step()
        row = {"epoch": epoch, "loss": float(np.mean(losses)), "train_acc": float(np.mean(accs)) if accs else None,
               "time_s": time.time() - t0}
        if val:
            r = evaluate_method(lambda: PrototypeClassifier(enc, device), val, K=5, episodes=5, seed=epoch)
            row["val_f1_k5"] = r["f1"] if r else None
        history.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}))
        score = row.get("val_f1_k5") or -row["loss"]
        if not val or score > best:
            best = score
            save_encoder(args.out, enc, cfg)
    with open(os.path.splitext(args.out)[0] + "_history.json", "w") as f:
        json.dump({"args": vars(args), "history": history}, f, indent=1)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
