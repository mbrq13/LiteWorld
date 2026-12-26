"""Command-space CEM. Only the current reference is known and held in prediction."""

import numpy as np
import torch

from liteworld.controllers.base import LIMIT


class CEM:
    def __init__(self, models, cfg, seed):
        self.models, self.cfg = models, cfg
        self.rng = torch.Generator().manual_seed(seed)
        self.limit = torch.tensor(LIMIT)
        self.radius = torch.tensor([0.36, 0.28, 0.46])
        self.mean = torch.zeros(cfg["horizon"], 3)
        self.last = torch.zeros(3)
        self.weights = torch.tensor([1.0, 1.0, 0.4])

    @torch.inference_mode()
    def plan(self, state, history, reference):
        cfg = self.cfg
        n, h = cfg["candidates"], cfg["horizon"]
        s = torch.as_tensor(state, dtype=torch.float32).expand(n, -1)
        ref = torch.as_tensor(reference, dtype=torch.float32)
        hist = torch.as_tensor(history, dtype=torch.float32)[None]
        codes = [model.encode(hist) for model in self.models]
        mean, std = self.mean, self.radius * 0.6
        for _ in range(cfg["iterations"]):
            # Correlate proposals across time and include the nominal sequence.
            noise = torch.randn((n, h + 1, 3), generator=self.rng)
            delta = mean + std * (0.8 * noise[:, :1] + 0.6 * noise[:, 1:])
            delta[0] = 0
            delta[1] = mean
            u = (ref + delta.clamp(-self.radius, self.radius)).clamp(-self.limit, self.limit)
            pred = torch.stack([m.rollout(s, u, z) for m, z in zip(self.models, codes)])
            avg = pred.mean(0)
            score = ((avg[:, :, :3] - ref).square() * self.weights).sum(-1)
            score += 1.2 * avg[:, :, 3:5].square().sum(-1) + 0.008 * avg[:, :, 5:7].square().sum(-1)
            score += 5 * torch.relu(0.29 - avg[:, :, 7]).square()
            du = u - torch.cat([self.last.expand(n, 1, -1), u[:, :-1]], 1)
            score += cfg["smooth"] * (du.square() * self.weights).sum(-1)
            score += cfg["intervention"] * ((u - ref).square() * self.weights).sum(-1)
            if len(self.models) > 1:
                score += cfg["uncertainty"] * (
                    pred[:, :, :, :3].var(0, unbiased=False) * self.weights
                ).sum(-1)
            elite = u[score.sum(-1).topk(cfg["elite"], largest=False).indices] - ref
            mean = elite.mean(0)
            std = elite.std(0, unbiased=False).clamp_min(0.025)
        self.mean = torch.cat((mean[1:], mean[-1:])) * 0.85
        self.last = (ref + mean[0]).clamp(-self.limit, self.limit)
        return self.last.numpy()


def feedback(state, reference, filtered):
    filtered[:] = 0.65 * filtered + 0.35 * state[:3]
    correction = 0.32 * (reference - filtered)
    correction[:2] -= 0.35 * state[3:5]
    correction -= np.clip(np.linalg.norm(state[3:5]) - 0.12, 0, 0.2) * reference
    return np.clip(
        reference + np.clip(correction, [-0.36, -0.28, -0.46], [0.36, 0.28, 0.46]), -LIMIT, LIMIT
    )
