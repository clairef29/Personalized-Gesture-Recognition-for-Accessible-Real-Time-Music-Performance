"""Few-shot enrollment, classifiers (ours + baselines), losses and metrics.

Class convention for a participant: 0 = no gesture (rest), 1..G = their gestures.
Every method gets the same enrollment data: K repetitions of each gesture and K rest
chunks. Ours additionally rejects inputs far from every prototype (open set).
"""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier


# ---------------------------------------------------------------------------
# Episodes on a participant's windows

def split_support_query(w, K, rng, classes=None):
    """Pick K repetitions per class for enrollment; queries are windows of all other reps.

    w: windows dict from preprocess.make_windows (keys X, y, rep).
    Transition windows (y == 0 but not in a rest rep) only appear as queries.
    Returns (support_idx, query_idx) or None if some class has <= K reps.
    """
    y, rep, raw = w["y"], w["rep"], w["raw"]
    classes = np.unique(y[y >= 0]) if classes is None else classes
    sup = []
    used_reps = set()
    for c in classes:
        mask = (y == c) & ((raw == 0) if c == 0 else True)  # rest support from rest frames only
        reps = np.unique(rep[mask])
        if len(reps) <= K:
            return None
        chosen = rng.choice(reps, K, replace=False)
        used_reps.update(chosen.tolist())
        sup.append(np.where(mask & np.isin(rep, chosen))[0])
    sup = np.concatenate(sup)
    query = np.where((y >= 0) & ~np.isin(rep, list(used_reps)))[0]
    return sup, query


# ---------------------------------------------------------------------------
# Losses for training the encoder

def prototypical_loss(emb_s, y_s, emb_q, y_q):
    classes = torch.unique(y_s)
    protos = torch.stack([emb_s[y_s == c].mean(0) for c in classes])
    logits = -torch.cdist(emb_q, protos) ** 2
    target = torch.searchsorted(classes, y_q)
    loss = F.cross_entropy(logits, target)
    acc = (logits.argmax(1) == target).float().mean()
    return loss, acc


def supcon_loss(emb, y, temperature=0.1):
    """Supervised contrastive loss (Khosla et al., 2020) on L2-normalized embeddings."""
    z = F.normalize(emb, dim=1)
    sim = z @ z.T / temperature
    n = len(y)
    self_mask = torch.eye(n, dtype=torch.bool, device=z.device)
    pos = (y[:, None] == y[None]) & ~self_mask
    sim = sim.masked_fill(self_mask, -1e9)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    has_pos = pos.any(1)
    loss = -(log_prob * pos).sum(1)[has_pos] / pos.sum(1)[has_pos]
    return loss.mean()


# ---------------------------------------------------------------------------
# Classifiers. All expose fit(X_support, y_support) and predict(X) -> class ids.

@torch.no_grad()
def embed(encoder, X, device="cpu", batch=1024):
    encoder.eval()
    out = []
    for i in range(0, len(X), batch):
        out.append(encoder(torch.as_tensor(X[i:i + batch], device=device)).cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 1), np.float32)


class PrototypeClassifier:
    """Nearest prototype in embedding space, with per-class distance threshold.

    tau_k = alpha * (95th percentile of support distances to c_k). Inputs farther than
    tau_k from their nearest prototype k are labeled 0 (no gesture). alpha=None disables
    rejection, leaving only the rest prototype.
    """

    def __init__(self, encoder, device="cpu", alpha=1.5):
        self.encoder, self.device, self.alpha = encoder, device, alpha

    def fit(self, X, y):
        e = embed(self.encoder, X, self.device)
        self.classes = np.unique(y)
        self.protos = np.stack([e[y == c].mean(0) for c in self.classes])
        d = np.linalg.norm(e - self.protos[np.searchsorted(self.classes, y)], axis=1)
        self.tau = np.array([np.percentile(d[y == c], 95) + 1e-6 for c in self.classes])
        return self

    def distances(self, X):
        e = embed(self.encoder, X, self.device)
        return np.linalg.norm(e[:, None] - self.protos[None], axis=-1)

    def predict(self, X):
        d = self.distances(X)
        k = d.argmin(1)
        pred = self.classes[k]
        if self.alpha is not None:
            reject = d[np.arange(len(d)), k] > self.alpha * self.tau[k]
            pred = np.where(reject, 0, pred)
        return pred


# Threshold scale per enrollment size, chosen by nested leave-one-participant-out on our 9
# participants (scripts/lopo.py): one repetition underestimates a gesture's spread, so at
# K=1 the threshold only hurts and rejection is left to the "no gesture" prototype.
ALPHA_BY_K = {1: None, 3: 2.0, 5: 1.5, 10: 1.25}


def default_alpha(K):
    """alpha for K enrollment repetitions (nearest tuned K, rounding towards stricter)."""
    if K <= 1:
        return None
    ks = sorted(k for k in ALPHA_BY_K if k > 1)
    return ALPHA_BY_K[min(ks, key=lambda k: (abs(k - K), -k))]


class KNNRaw:
    """1-nearest neighbor on raw normalized keypoint windows."""

    def fit(self, X, y):
        self.X, self.y = X.reshape(len(X), -1), y
        return self

    def predict(self, X):
        Q = torch.as_tensor(X.reshape(len(X), -1))
        d = torch.cdist(Q, torch.as_tensor(self.X))
        return self.y[d.argmin(1).numpy()]


class PerUserMLP:
    """Small MLP trained from scratch on the user's enrollment windows only."""

    def __init__(self, seed=0):
        self.m = MLPClassifier(hidden_layer_sizes=(128,), max_iter=300, random_state=seed)

    def fit(self, X, y):
        self.m.fit(X.reshape(len(X), -1), y)
        return self

    def predict(self, X):
        return self.m.predict(X.reshape(len(X), -1))


class LinearProbe:
    """Pretrained encoder (cross-entropy on public data) + new linear head fit on the user's examples."""

    def __init__(self, encoder, device="cpu"):
        self.encoder, self.device = encoder, device
        self.m = LogisticRegression(max_iter=1000, C=1.0)

    def fit(self, X, y):
        self.m.fit(embed(self.encoder, X, self.device), y)
        return self

    def predict(self, X):
        return self.m.predict(embed(self.encoder, X, self.device))


# ---------------------------------------------------------------------------

def macro_f1(y_true, y_pred):
    labels = np.unique(y_true)
    return f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
