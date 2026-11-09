"""Batch augmentations on normalized keypoint windows, torch tensors (B, W, 21, d)."""
import math
import torch


def rotate_scale(x, max_deg=15.0, scale=(0.9, 1.1), aniso=(0.85, 1.18)):
    B = x.shape[0]
    th = (torch.rand(B, device=x.device) * 2 - 1) * math.radians(max_deg)
    s = torch.empty(B, device=x.device).uniform_(*scale)
    a = torch.empty(B, device=x.device).uniform_(*aniso)
    c, si = torch.cos(th), torch.sin(th)
    R = torch.stack([torch.stack([c, -si], -1), torch.stack([si, c], -1)], -2)  # (B,2,2)
    R = R * s[:, None, None]
    R[:, 0, :] *= a[:, None]
    xy = torch.einsum("bij,btkj->btki", R, x[..., :2])
    return torch.cat([xy, x[..., 2:] * s[:, None, None, None]], -1)


def jitter(x, sigma=0.02):
    return x + sigma * torch.randn_like(x)


def tremor(x, amp=(0.0, 0.08), freq=(4.0, 12.0), fps=30.0):
    """Synthetic tremor in the 4-12 Hz band, in normalized (wrist-origin) coordinates.

    Whole-hand translation is cancelled by wrist normalization, so tremor appears as an
    oscillating rotation about the wrist (amplitude `amp` radians) plus per-joint
    oscillation growing with distance from the wrist (amplitude `amp` palm units at a
    distance of one palm).
    """
    B, W = x.shape[:2]
    A = torch.empty(B, 1, device=x.device).uniform_(*amp)
    f = torch.empty(B, 1, device=x.device).uniform_(*freq)
    t = torch.arange(W, device=x.device).float().view(1, W) / fps
    th = A * torch.sin(2 * math.pi * f * t + 2 * math.pi * torch.rand(B, 1, device=x.device))  # (B, W)
    c, s = torch.cos(th)[..., None], torch.sin(th)[..., None]
    xr, yr = x[..., 0], x[..., 1]
    rot = torch.stack([c * xr - s * yr, s * xr + c * yr], -1)
    x = torch.cat([rot, x[..., 2:]], -1)
    dist = x[..., :2].norm(dim=-1, keepdim=True)  # (B, W, 21, 1)
    phase = 2 * math.pi * torch.rand(B, 1, 21, x.shape[-1], device=x.device)
    joint = A[..., None, None] * dist * torch.sin(2 * math.pi * f[..., None, None] * t[..., None, None] + phase)
    return x + joint


def keypoint_dropout(x, p=0.05):
    """Replace random joints by the wrist position (simulates bad detections)."""
    mask = torch.rand(x.shape[:3], device=x.device) < p
    return torch.where(mask[..., None], torch.zeros_like(x), x)


def time_warp(x, factor=(0.8, 1.25)):
    """Resample each window at a random speed and crop/pad back to W (anchored at the end)."""
    B, W = x.shape[:2]
    f = torch.empty(B, device=x.device).uniform_(*factor)
    # source index for output step j (counting back from the last frame)
    j = torch.arange(W, device=x.device).float()
    src = (W - 1) - (W - 1 - j)[None] * f[:, None]
    src = src.clamp(0, W - 1)
    lo = src.floor().long()
    hi = (lo + 1).clamp(max=W - 1)
    w = (src - lo.float())[..., None, None]
    gather = lambda idx: torch.gather(x, 1, idx[..., None, None].expand(-1, -1, *x.shape[2:]))
    return gather(lo) * (1 - w) + gather(hi) * w


def augment(x, strong_tremor=False):
    x = rotate_scale(x)
    x = time_warp(x)
    x = tremor(x, amp=(0.0, 0.15) if strong_tremor else (0.0, 0.05))
    x = jitter(x)
    x = keypoint_dropout(x)
    return x


def static_to_window(pose, W=16):
    """Turn static poses (B, 21, d) into pseudo-windows (B, W, 21, d) with slow drift.

    Used to pretrain the temporal encoder on image datasets such as HaGRID.
    """
    B, _, d = pose.shape
    t = torch.linspace(0, 1, W, device=pose.device).view(1, W, 1, 1)
    drift = 0.1 * torch.randn(B, 1, 1, d, device=pose.device) * t
    x = pose[:, None].expand(B, W, 21, d) + drift
    return x + 0.01 * torch.randn_like(x)
