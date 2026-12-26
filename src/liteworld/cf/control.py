"""No simulator handle or scenario labels in the decision boundary."""

from functools import lru_cache

import numpy as np
import torch

from liteworld.cf.data import LIMIT, RAD, H, commands
from liteworld.cf.model import load, predict


@lru_cache(None)
def networks(method, seed):
    return [load(k, seed) for k in (["direct", "latent"] if method == "hybrid" else [method])]


@torch.inference_mode()
def forecast(method, seed, x, u):
    outputs = [predict(m, c, x, u) for m, c in networks(method, seed)]
    p, s = [torch.stack(z) for z in zip(*outputs)]
    return p.mean(0), s.mean(0), p.std(0, unbiased=False)


def constrain(ref, u):
    return np.clip(ref + np.clip(u - ref, -RAD, RAD), -LIMIT, LIMIT)


def decide(method, seed, mode, x, ref, base, last, obstacle=False, external=False):
    # Keep the depth controller's steering when it has a nearby obstacle in view.
    bank = commands(ref)
    bank = np.vstack([base, bank, base - [0.36, 0, 0], base + [0.3, 0, 0]])
    if obstacle:
        bank[:, 1:] = base[1:]
    u = constrain(ref, bank)
    if external:
        u[:, 0] = np.clip(u[:, 0], -1, 1)
        u[:, 1:] = ref[1:]
    p, s, sd = forecast(
        method,
        seed,
        torch.as_tensor(x, dtype=torch.float32).expand(len(u), -1),
        torch.tensor(u, dtype=torch.float32)[:, None].expand(-1, H, -1),
    )
    p, s, sd = p.numpy(), s.numpy(), sd.numpy()
    tracking = ((s[:, :, :3] - ref) ** 2 * [1, 0.6, 0.35]).sum(-1).mean(-1)
    stability = np.maximum(0.26 - s[:, :, 7], 0).mean(1) + 0.2 * np.linalg.norm(
        s[:, :, 3:5], axis=2
    ).mean(1)
    cost = (
        0.12 * tracking
        + 0.15 * stability
        - 0.085 * s[:, -1, 9]
        + 0.24 * ((u - base) ** 2).sum(1)
        + 0.055 * ((u - last) ** 2).sum(1)
    )
    risk = p if mode != "tail" else 0.65 * p + 0.35 * np.minimum(1, p / 0.2)
    penalty = (risk + 0.4 * sd) @ np.array([0.18, 1.0, 0.7])
    ok = (p[:, 1] < 0.18) & (p[:, 2] < 0.22)
    fallback = mode == "chance" and not ok.any()
    if fallback:
        # Minimum estimated severity within the same bounded command bank.
        i = penalty.argmin()
    elif mode == "chance":
        i = np.where(ok, cost + 0.12 * penalty, np.inf).argmin()
    else:
        i = (cost + penalty).argmin()
    return u[i], p[i], int(fallback), p[0], i
