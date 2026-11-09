"""Temporal encoders mapping a keypoint window (B, W, 21, d) to an embedding (B, emb)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def window_features(x):
    """Positions + velocities, flattened per frame: (B, W, 21, d) -> (B, W, 2*21*d)."""
    B, W = x.shape[:2]
    pos = x.reshape(B, W, -1)
    vel = torch.diff(pos, dim=1, prepend=pos[:, :1])
    return torch.cat([pos, vel], -1)


class TemporalBlock(nn.Module):
    def __init__(self, ch, dilation, k=3, dropout=0.1):
        super().__init__()
        pad = dilation * (k - 1) // 2
        self.conv1 = nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation)
        self.n1, self.n2 = nn.GroupNorm(8, ch), nn.GroupNorm(8, ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.drop(F.gelu(self.n1(self.conv1(x))))
        h = self.drop(self.n2(self.conv2(h)))
        return F.gelu(x + h)


class TCNEncoder(nn.Module):
    def __init__(self, dims=2, hidden=128, emb=64, layers=4, dropout=0.1):
        super().__init__()
        self.inp = nn.Conv1d(2 * 21 * dims, hidden, 1)
        self.blocks = nn.Sequential(*[TemporalBlock(hidden, 2 ** i, dropout=dropout) for i in range(layers)])
        self.out = nn.Linear(2 * hidden, emb)

    def forward(self, x):
        h = self.blocks(self.inp(window_features(x).transpose(1, 2)))  # (B, hidden, W)
        h = torch.cat([h.mean(-1), h[..., -1]], -1)  # average + most recent frame
        return self.out(h)


class GRUEncoder(nn.Module):
    def __init__(self, dims=2, hidden=128, emb=64, layers=2, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(2 * 21 * dims, hidden, layers, batch_first=True, dropout=dropout)
        self.out = nn.Linear(hidden, emb)

    def forward(self, x):
        _, h = self.gru(window_features(x))
        return self.out(h[-1])


def build_encoder(arch="tcn", **kw):
    return {"tcn": TCNEncoder, "gru": GRUEncoder}[arch](**kw)


def pick_device(name="auto"):
    """'auto' picks CUDA (AWS), then Apple-silicon GPU (MPS), then CPU."""
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def save_encoder(path, model, config):
    torch.save({"state_dict": model.state_dict(), "config": config}, path)


def load_encoder(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = build_encoder(cfg["arch"], dims=cfg["dims"], hidden=cfg["hidden"], emb=cfg["emb"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), cfg
