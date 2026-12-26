"""A common sequence-to-outcome interface for direct and recurrent predictors."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from liteworld.cf.data import ROOT, RUN, H
from liteworld.v2.data import manifest


def inputs(h, d, t):
    indices = np.maximum(0, t[:, None] + np.arange(-9, 1))
    # Three temporal views. Store pooled depth only once per reference.
    pics = (
        d[indices[:, [0, 4, 9]]].reshape(len(t), 3, 10, 8, 10, 8).mean((3, 5), dtype=np.float32)
        / 255
    )
    return np.concatenate([h[indices].reshape(len(t), -1), pics.reshape(len(t), -1)], axis=1)


def dataset(split, n=None):
    xs = []
    us = []
    ys = []
    for path in sorted((ROOT / split).glob("*.npz"))[:n]:
        with np.load(path) as f:
            x = inputs(f["h"], f["d"], f["t"])
            xs.append(x)
            us.append(f["u"])
            ys.append(f["y"])
    return tuple(torch.tensor(np.concatenate(arr), dtype=torch.float32) for arr in (xs, us, ys))


def conventional():
    # Independently collected trajectories, no branching or privileged annotations in inputs.
    rng = np.random.default_rng(119)
    rows = []
    for path in manifest("full")["train"]:
        with np.load(path) as f:
            h, d, u, e, q = [f[k] for k in ("h", "depth", "u", "event", "poses")]
            t = np.arange(len(u) if e[-1, 1] else len(u) - H + 1)
            if not len(t):
                continue
            t = rng.choice(t, min(len(t), 20), replace=False)
            i = t[:, None] + np.arange(H)
            valid = i < len(u)
            k = i.clip(max=len(u) - 1)
            delta = q[k + 1, :2] - q[t, None, :2]
            y = np.concatenate([h[k + 1, :9], e[k], delta, valid[..., None]], -1) * valid[..., None]
            rows.append((inputs(h, d, t), u[k], y))
    x, u, y = [np.concatenate(a).astype("f") for a in zip(*rows)]
    idx = rng.choice(len(x), 30000, replace=False)
    return tuple(torch.from_numpy(a[idx]) for a in (x, u, y))


class Model(nn.Module):
    def __init__(self, arch):
        super().__init__()
        self.arch = arch
        self.register_buffer("mu", torch.zeros(780))
        self.register_buffer("sd", torch.ones(780))
        self.register_buffer(
            "scale", torch.tensor([1, 0.5, 0.6, 0.18, 0.18, 1.0, 1.0, 0.3, 0.3, 0.5, 0.35])
        )
        self.encoder = nn.Sequential(
            nn.Linear(780, 128), nn.SiLU(), nn.Linear(128, 80), nn.LayerNorm(80)
        )
        if arch == "latent":
            self.cell = nn.GRU(3, 80, batch_first=True)
            dim = 80
        else:
            dim = 80 + H * 3 + H
            self.register_buffer("mask", torch.ones(H, H).tril())
        self.head = nn.Sequential(nn.Linear(dim, 144), nn.SiLU(), nn.Linear(144, 14))

    def forward(self, x, u):
        x = ((x - self.mu) / self.sd).clamp(-6, 6)
        if self.arch == "blind":
            x = F.pad(x[:, :480], (0, 300))
        z = self.encoder(x)
        if self.arch == "latent":
            features = self.cell(u, z[None])[0]
        else:
            prefix = (u[:, None] * self.mask[None, :, :, None]).flatten(2)
            features = torch.cat(
                [z[:, None].expand(-1, H, -1), prefix, self.mask.expand(len(x), -1, -1)], -1
            )
        output = self.head(features)
        return output[:, :, 0:3], output[:, :, 3:] * self.scale


def cumulative(logits):
    return 1 - (1 - logits.sigmoid()).cumprod(1)


def objective(net, x, u, y, rank):
    k = u.shape[1]
    logits, p = net(x.repeat_interleave(k, 0), u.flatten(0, 1))
    y = y.flatten(0, 1)
    event = y[..., 9:12]
    valid = y[..., 14]
    active = (event.cumsum(1, dtype=torch.int32) - event == 0) * valid[..., None]
    loss = (
        F.binary_cross_entropy_with_logits(logits, event, reduction="none") * active
    ).sum() / active.sum()
    tgt = torch.cat((y[..., :9], y[..., 12:14]), -1)
    err = (((p - tgt) / net.scale).square().mean(-1) * valid).sum() / valid.sum()
    risk = cumulative(logits)
    labels = event.amax(1)
    # Rank probability of a bad event across alternatives within a state.
    score = torch.logit((1 - (-F.softplus(logits).sum(1)).exp()).clamp(1e-5, 1 - 1e-5)).reshape(
        -1, k, 3
    )
    b = labels.reshape(-1, k, 3)
    pos = (b[:, :, None] > b[:, None, :]).float()
    pairing = (F.softplus(score[:, None, :] - score[:, :, None]) * pos).sum() / pos.sum().clamp_min(
        1
    )
    return loss + 0.12 * err + rank * pairing, risk[:, -1], labels


def load(name, seed):
    ck = torch.load(RUN / f"{name}_{seed}.pt", map_location="cpu", weights_only=True)
    net = Model(ck["arch"])
    net.load_state_dict(ck["state"])
    return net.eval(), torch.tensor(ck["cal"], dtype=torch.float32)


def predict(net, cal, x, u):
    logits, states = net(x, u)
    raw = cumulative(logits)[:, -1]
    risk = (torch.logit(raw.clamp(1e-6, 1 - 1e-6)) * cal[:, 0] + cal[:, 1]).sigmoid()
    return risk, states
