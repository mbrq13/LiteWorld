"""Residual prediction in normalized coordinates, with a frozen rollout context."""

import torch
from torch import nn


class World(nn.Module):
    def __init__(self, context=True, length=10):
        super().__init__()
        self.encoder = (
            nn.Sequential(
                nn.Flatten(), nn.Linear(48 * length, 96), nn.SiLU(), nn.Linear(96, 16), nn.Tanh()
            )
            if context
            else None
        )
        self.net = nn.Sequential(
            nn.Linear(28 if context else 12, 224),
            nn.SiLU(),
            nn.Linear(224, 224),
            nn.SiLU(),
            nn.Linear(224, 224),
            nn.SiLU(),
            nn.Linear(224, 9),
        )
        for k, n in (("s", 9), ("u", 3), ("h", 48)):
            self.register_buffer(k + "m", torch.zeros(n))
            self.register_buffer(k + "d", torch.ones(n))

    @torch.no_grad()
    def normalize_from_train(self, s, h, u, y):
        for k, x in zip("shu", (s, h, u)):
            x = x.flatten(0, -2)
            getattr(self, k + "m").copy_(x.mean(0))
            getattr(self, k + "d").copy_(x.std(0).clamp_min(1e-4))

    def encode(self, h):
        if self.encoder is not None:
            return self.encoder((h - self.hm) / self.hd)

    def rollout(self, s, u, z):
        x = (s - self.sm) / self.sd
        predictions = []
        if z is not None:
            z = z.expand(len(s), -1)
        for a in ((u - self.um) / self.ud).unbind(1):
            inputs = (x, a, z) if z is not None else (x, a)
            x = x + self.net(torch.cat(inputs, -1))
            predictions.append(x)
        return torch.stack(predictions, 1) * self.sd + self.sm

    def forward(self, s, h, u):
        return self.rollout(s, u, self.encode(h))


def restore(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = World(ck["context"], ck["cfg"]["history"])
    model.load_state_dict(ck["state"])
    return model.to(device).eval()
