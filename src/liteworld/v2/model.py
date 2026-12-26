"""Causal multimodal identification and command-conditioned imagination."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from liteworld.v2.data import CFG, manifest


def optics(depth):
    """Cache 2x2 pixel averages. The onboard path uses this same operator."""
    return F.avg_pool2d(depth.float().unsqueeze(1), 2).squeeze(1) / 255.0


def geometry(d):
    pooled = F.adaptive_avg_pool2d(d[:, None], (5, 5)).flatten(1)
    # Upper central strip encodes obstacle edges that averaging could erase.
    strip = F.adaptive_max_pool2d(-d[:, None, d.shape[1] // 5 : d.shape[1] * 2 // 5], (1, 10))
    return torch.cat((pooled, -strip.flatten(1)), 1)


class Cache:
    """GPU resident observations. Only integer window centers are shuffled."""

    def __init__(self, stage, split, device="cuda"):
        self.files = manifest(stage)[split]
        H = CFG["horizon"]
        records = []
        self.ranges = []
        offset = 0
        for path in self.files:
            with np.load(path) as d:
                n = len(d["u"])
                # Row j stores observation j, command j, and event on j -> j+1.
                records.append(
                    (
                        d["h"],
                        d["depth"],
                        np.vstack([d["u"], d["u"][-1]]),
                        np.vstack([d["event"], np.zeros(3, bool)]),
                    )
                )
                self.ranges.append((offset, offset + n))
                offset += n + 1
        self.h, self.d, self.u, self.e = [
            torch.as_tensor(np.concatenate(xs), device=device) for xs in zip(*records)
        ]
        del records
        self.h, self.u, self.e = self.h.float(), self.u.float(), self.e.float()
        self.d = torch.cat([optics(d) for d in self.d.split(1024)])
        self.g = torch.cat([geometry(d) for d in self.d.split(1024)])
        # Include failure windows even if a fall truncated the record.
        centers = []
        for a, b in self.ranges:
            end = b if bool(self.e[b - 1, 1].item()) else b - H + 1
            centers.extend((t, a, b) for t in range(a, end))
        self.ids = torch.tensor(centers, device=device)
        self.steps = torch.arange(H, device=device)
        self.times = {}

    def batch(self, idx, length, vision=True):
        if length not in self.times:
            self.times[length] = torch.arange(1 - length, 1, device=self.h.device)
        t, start, end = self.ids.index_select(0, idx).T
        past = torch.maximum(t[:, None] + self.times[length], start[:, None])
        h = self.h[past]
        imgs = self.d[past[:, [0, (length - 1) // 2, -1]]] if vision else None
        future = t[:, None] + self.steps
        mask = future < end[:, None]
        at = torch.minimum(future, end[:, None] - 1)
        return h, imgs, self.u[at], self.h[at + 1, :9], self.g[at + 1], self.e[at], mask


class Belief(nn.Module):
    """Gaussian filtering alternative, with posterior regularized against an action prior."""

    def __init__(self):
        super().__init__()
        self.cell = nn.GRUCell(16 + 3, 96)
        self.prior = nn.Linear(96, 32)
        self.posterior = nn.Linear(96 + 96, 32)
        self.out = nn.Linear(112, 96)

    def forward(self, x, u):
        h, z = x.new_zeros(len(x), 96), x.new_zeros(len(x), 16)
        kl = 0.0
        for obs, cmd in zip(x.unbind(1), u.unbind(1)):
            h = self.cell(torch.cat((z, cmd), 1), h)
            pm, pl = self.prior(h).chunk(2, 1)
            qm, ql = self.posterior(torch.cat((h, obs), 1)).chunk(2, 1)
            pl, ql = pl.clamp(-3, 2), ql.clamp(-3, 2)
            kl = kl + 0.5 * (pl - ql + ((qm - pm).square() + ql.exp()) * (-pl).exp() - 1).mean()
            z = qm + torch.randn_like(qm) * (0.5 * ql).exp() if self.training else qm
        return self.out(torch.cat((h, z), 1)), kl / x.shape[1]


class Pool5(nn.Module):
    def forward(self, x):
        return x if x.shape[-1] == 5 else F.adaptive_avg_pool2d(x, (5, 5))


class Predictor(nn.Module):
    def __init__(self, arch="gru", length=10, vision=True, aux=True, steps=8):
        super().__init__()
        self.spec = dict(arch=arch, length=length, vision=vision, aux=aux, steps=steps)
        for key, n in [("h", 48), ("u", 3), ("g", 35)]:
            self.register_buffer(key + "m", torch.zeros(n))
            self.register_buffer(key + "s", torch.ones(n))
        self.register_buffer("weight", torch.ones(3))
        self.register_buffer("cal", torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]))
        self.proprio = nn.Sequential(nn.Linear(48, 64), nn.SiLU())
        if vision:
            self.cnn = nn.Sequential(
                nn.Conv2d(1, 8, 5, 2, 2),
                nn.SiLU(),
                nn.Conv2d(8, 16, 3, 2, 1),
                nn.SiLU(),
                nn.Conv2d(16, 24, 3, 2, 1),
                nn.SiLU(),
                Pool5(),
                nn.Flatten(),
                nn.Linear(600, 64),
                nn.SiLU(),
            )
            # Latest available frame at each timestep, with no later observation.
            route = torch.zeros(length, 3)
            for i in range(length):
                route[i, 2 if i == length - 1 else (1 if i >= (length - 1) // 2 else 0)] = 1.0
            self.register_buffer("route", route)
        self.fuse = nn.Sequential(nn.Linear(128 if vision else 64, 96), nn.LayerNorm(96), nn.SiLU())
        if arch == "gru":
            self.temporal = nn.GRU(96, 96, batch_first=True)
        elif arch == "attention":
            self.pos = nn.Parameter(torch.randn(1, length, 96) * 0.1)
            self.temporal = nn.TransformerEncoderLayer(
                96, 4, 192, dropout=0.0, batch_first=True, norm_first=True
            )
        elif arch == "rssm":
            self.temporal = Belief()
        else:
            raise KeyError(arch)
        self.initial = nn.Sequential(nn.Linear(96 + 9, 128), nn.Tanh())
        self.transition = nn.GRU(3 + 9, 128, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(128 + 96 + 3, 128), nn.SiLU(), nn.Linear(128, 9 + 3 + 35)
        )

    @torch.no_grad()
    def stats(self, train):
        for name in ("h", "u", "g"):
            x = getattr(train, name)
            getattr(self, name + "m").copy_(x.mean(0))
            getattr(self, name + "s").copy_(x.std(0).clamp_min(0.03))
        # Temper the inverse frequency. Remove corresponding log odds at inference.
        self.weight.copy_(train.e.mean(0).clamp_min(0.001).rsqrt().clamp(2, 16))

    def encode(self, h, d):
        norm = (h - self.hm) / self.hs
        x = self.proprio(norm)
        if self.spec["vision"]:
            z = self.cnn((d.flatten(0, 1)[:, None] - 0.45) * 3).view(len(h), 3, -1)
            x = torch.cat((x, self.route @ z), 2)
        x = self.fuse(x)
        if self.spec["arch"] == "rssm":
            return self.temporal(x, norm[:, :, -3:])
        if self.spec["arch"] == "attention":
            return self.temporal(x + self.pos)[:, -1], 0.0
        return self.temporal(x)[1][0], 0.0

    def rollout(self, s, z, u):
        """Output at k uses commands through k, no teacher forcing or future frames."""
        z = z.expand(len(u), -1)
        x = ((s - self.hm[:9]) / self.hs[:9]).expand(len(u), -1)
        cmd = (u - self.um) / self.us
        init = self.initial(torch.cat((z, x), 1))
        seq = torch.cat((cmd, x[:, None].expand(-1, u.size(1), -1)), 2)
        feat = self.transition(seq, init[None])[0]
        out = self.head(torch.cat((feat, z[:, None].expand(-1, u.size(1), -1), cmd), 2))
        state = s[:, None] + out[:, :, :9] * self.hs[:9]
        raw = out[:, :, 9:12]
        geom = out[:, :, 12:] * self.gs + self.gm
        return state, raw, geom

    def risk(self, raw):
        hazard = ((raw - self.weight.log()) * self.cal[0] + self.cal[1]).sigmoid()
        return 1 - (1 - hazard).cumprod(1)


def losses(net, batch, training=True):
    h, d, u, y, g, e, mask = batch
    n = net.spec["steps"] if training else u.size(1)
    z, kl = net.encode(h, d)
    state, logits, geom = net.rollout(h[:, -1, :9], z, u[:, :n])
    valid = mask[:, :n].float()
    err = ((state - y[:, :n]) / net.hs[:9]).square()
    physical = 0.4 * err[:, 0].mean() + 0.6 * (err.mean(-1) * valid).sum() / valid.sum()
    aux = (((geom - g[:, :n]) / net.gs).square().mean(-1) * valid).sum() / valid.sum()
    # Discrete first-event hazards. Censor after the event and after termination.
    events = e[:, :n]
    at_risk = (events.cumsum(1, dtype=torch.int32) - events == 0) * valid[:, :, None]
    bce = F.binary_cross_entropy_with_logits(
        logits, events, pos_weight=net.weight, reduction="none"
    )
    hazard = (bce * at_risk).sum() / at_risk.sum()
    loss = physical + 0.7 * hazard + 0.015 * kl
    if net.spec["aux"]:
        loss = loss + 0.20 * aux
    return loss, torch.stack([physical, hazard, aux]), (state, logits, geom, z)
