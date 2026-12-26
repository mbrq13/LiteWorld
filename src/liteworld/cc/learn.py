"""Fixed-library recovery predictors and selective decisions. See docs/cc/LEARNING.md."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

KINDS = ("direct", "quantile", "rank", "gru", "standard", "risk")
_BATCH = 128
_QUANTILES = 11
_RISK_CAP = 0.5
_MARGINS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8)
_MIN_SELECTED = 16
_SE_PENALTY = 2.5


class _Model(nn.Module):
    """Each output column has a fixed candidate identity. Only history and ID enter."""

    def __init__(self, kind, actions):
        super().__init__()
        if kind not in KINDS or actions < 2:
            raise ValueError("Expected a known kind and at least one alternative to no-op")
        self.kind = kind
        self.actions = actions
        self.register_buffer("mu", torch.zeros(45))
        self.register_buffer("sd", torch.ones(45))
        self.register_buffer("use_id", torch.tensor(float(kind != "standard")))
        self.encoder = (
            nn.GRU(45, 96, batch_first=True)
            if kind == "gru"
            else nn.Sequential(nn.Flatten(), nn.Linear(450, 96), nn.SiLU())
        )
        outputs = actions if kind in ("standard", "risk") else actions - 1
        if kind == "quantile":
            outputs *= _QUANTILES
            self.register_buffer("tau", (torch.arange(_QUANTILES) + 0.5) / _QUANTILES)
        self.head = nn.Sequential(nn.Linear(97, 64), nn.SiLU(), nn.Linear(64, outputs))

    def forward(self, x, c):
        x = ((x - self.mu) / self.sd).clamp(-6, 6)
        h = self.encoder(x)[1][-1] if self.kind == "gru" else self.encoder(x)
        identity = (2 * c[:, None] - 1) * self.use_id
        z = self.head(torch.cat((h, identity), dim=1))
        if self.kind == "quantile":
            return z.unflatten(1, (self.actions - 1, _QUANTILES))
        return z

    def scores(self, z):
        if self.kind == "risk":
            return z.sigmoid()
        if self.kind == "standard":
            return z - z[:, :1]
        if self.kind == "quantile":
            z = z.mean(-1)  # Midpoint quadrature of the conditional quantile function.
        return F.pad(z, (1, 0))

    def loss(self, z, y, success):
        if self.kind == "risk":
            return F.binary_cross_entropy_with_logits(z, 1 - success)
        if self.kind == "standard":
            return F.mse_loss(z, y)
        target = y[:, 1:] - y[:, :1]
        if self.kind == "quantile":
            err = target.unsqueeze(-1) - z
            return torch.maximum(self.tau * err, (self.tau - 1) * err).mean()
        anchor = F.mse_loss(z, target)
        if self.kind == "rank":
            # One direction per unordered pair, weighted by the observed utility gap.
            s = self.scores(z)
            gap = (y[:, :, None] - y[:, None, :]).clamp_min(0)
            penalty = F.softplus((s[:, None, :] - s[:, :, None]) / 0.2)
            pairs = self.actions * (self.actions - 1) // 2
            return anchor + 0.1 * (gap * penalty).sum((1, 2)).mean() / pairs
        return anchor


def _inputs(x, c):
    x = np.asarray(x, dtype=np.float32)
    c = np.asarray(c)
    if x.ndim != 3 or x.shape[1:] != (10, 45) or not np.isfinite(x).all():
        raise ValueError("Expected finite x[N,10,45]")
    if c.shape != (len(x),) or not np.isin(c, [0, 1]).all():
        raise ValueError("Expected binary controller IDs c[N]")
    return x, c


def _tensor(array, device):
    return torch.as_tensor(np.ascontiguousarray(array, dtype=np.float32), device=device)


def _batches(n, seed, steps, device):
    # Dedicated CPU generator keeps the schedule independent of architecture and device.
    rng = torch.Generator().manual_seed(int(seed))
    splits = (n + _BATCH - 1) // _BATCH
    while steps > 0:
        order = torch.randperm(n, generator=rng).to(device)
        for idx in order.tensor_split(splits):
            yield idx
            steps -= 1
            if steps == 0:
                return


def fit(data, kind, seed, steps, device, *, use_id=None):
    """Train one predictor for exactly `steps` updates on training rows only."""
    x, c = _inputs(data["x"], data["c"])
    y, success = np.asarray(data["y"], dtype=np.float32), np.asarray(data["success"])
    if not len(x) or y.ndim != 2 or len(y) != len(x) or not np.isfinite(y).all():
        raise ValueError("Expected nonempty, finite y[N,A] aligned with x")
    if success.shape != y.shape or not np.isin(success, [0, 1]).all():
        raise ValueError("Expected binary success[N,A] aligned with y")
    if not isinstance(steps, (int, np.integer)) or steps <= 0:
        raise ValueError("Expected a positive integer update budget")

    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(int(seed))
        model = _Model(kind, y.shape[1])
    if use_id is not None:
        model.use_id.fill_(float(use_id))
    if c.min() == c.max():
        model.use_id.zero_()  # A single training controller cannot identify an ID effect.
    model.to(device)
    x, c, y, success = (_tensor(a, device) for a in (x, c, y, success))
    sd, mu = torch.std_mean(x, dim=(0, 1), correction=0)
    model.mu.copy_(mu)
    model.sd.copy_(sd.clamp_min(0.03))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.004)
    for idx in _batches(len(x), seed, steps, device):
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(model(x[idx], c[idx]), y[idx], success[idx])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
    return model.eval()


@torch.inference_mode()
def predict(model, x, c):
    """Return [N,A] advantages with a zero initial column, or absolute failure risks."""
    x, c = _inputs(x, c)
    device = model.mu.device
    out = np.empty((len(x), model.actions), dtype=np.float32)
    for start in range(0, len(x), 1024):
        rows = slice(start, start + 1024)
        z = model(_tensor(x[rows], device), _tensor(c[rows], device))
        out[rows] = model.scores(z).cpu().numpy()
    return out


def save(model, path):
    """Write an inference checkpoint including the training-only preprocessing."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = dict(kind=model.kind, actions=model.actions, state=model.state_dict())
    torch.save(state, path)


def load(path, device="cpu"):
    """Restore a predictor without loading data or estimating any statistics."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    with torch.random.fork_rng(devices=[]):
        model = _Model(checkpoint["kind"], checkpoint["actions"])
    model.load_state_dict(checkpoint["state"])
    return model.to(device).eval()


def _propose(scores, risk, cap):
    """Select *before* observing returns. Ties go to the first column, no-op first."""
    scores, risk = np.asarray(scores), np.asarray(risk)
    if scores.ndim != 2 or not scores.shape[1] or scores.shape != risk.shape:
        raise ValueError("Expected aligned scores and risk matrices [N,A]")
    if not np.isfinite(scores).all() or (scores[:, 0] != 0).any():
        raise ValueError("Expected finite advantages with zero in column 0")
    if not ((risk >= 0) & (risk <= 1)).all():
        raise ValueError("Expected finite failure probabilities in [0,1]")
    feasible = (risk <= cap) & (risk <= risk[:, :1])
    feasible[:, 0] = True
    action = np.where(feasible, scores, -np.inf).argmax(1)
    return action, scores[np.arange(len(action)), action]


def calibrate(scores, risk, y):
    """Choose a margin on disjoint calibration keys, one independent state per row."""
    action, gain = _propose(scores, risk, _RISK_CAP)
    y = np.asarray(y, dtype=np.float64)
    if y.shape != np.shape(scores) or not np.isfinite(y).all():
        raise ValueError("Expected finite y[N,A] aligned with scores")
    n = len(y)
    realized = y[np.arange(n), action] - y[:, 0]
    grid = []
    best, margin = 0.0, None  # Abstain everywhere unless a supported rule beats zero.
    for threshold in reversed(_MARGINS):
        take = gain > threshold
        selected = int(take.sum())
        delta = np.where(take, realized, 0.0)
        mean = float(delta.mean()) if n else None
        se = float(delta.std(ddof=1) / np.sqrt(n)) if n > 1 else None
        adjusted = mean - _SE_PENALTY * se if se is not None else None
        grid.append(dict(margin=threshold, selected=selected, mean=mean, se=se, adjusted=adjusted))
        if selected >= _MIN_SELECTED and adjusted > best:
            best, margin = adjusted, threshold
    return dict(
        margin=margin,
        risk_cap=_RISK_CAP,
        actions=y.shape[1],
        n=n,
        min_selected=_MIN_SELECTED,
        se_penalty=_SE_PENALTY,
        grid=grid,
    )


def choose(scores, risk, params):
    """Apply a frozen calibration rule without any realized outcomes."""
    action, gain = _propose(scores, risk, params["risk_cap"])
    if np.shape(scores)[1] != params["actions"]:
        raise ValueError("Action count differs from calibration")
    if params["margin"] is None:
        return np.zeros_like(action)
    return np.where(gain > params["margin"], action, 0)
