"""Construct causal windows within each episode. The history ends at s[t]."""

import json
from pathlib import Path

import numpy as np
import torch


def windows(d, length, horizon):
    s, u = d["s"], d["u"]
    # Previous executed action and previous command accompany each observed state.
    observed = np.column_stack((s[1:], d["q"][1:, 7:], d["v"][1:, 6:], d["action"][:, -1], u))
    ts = np.arange(length, len(u) - horizon + 1)
    return (
        s[ts],
        observed[ts[:, None] + np.arange(-length, 0)],
        u[ts[:, None] + np.arange(horizon)],
        s[ts[:, None] + np.arange(1, horizon + 1)],
    )


def tensors(stage, split, cfg, device):
    files = json.loads(Path(f"results/{stage}_manifest.json").read_text())[split]
    parts = []
    for path in files:
        with np.load(path) as data:
            parts.append(windows(data, cfg["history"], cfg["horizon"]))
    return tuple(
        torch.as_tensor(np.concatenate(items), device=device, dtype=torch.float32)
        for items in zip(*parts)
    )
