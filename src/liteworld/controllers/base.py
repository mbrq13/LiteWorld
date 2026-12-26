"""Frozen CTS deployment contract. All angles and rates are in radians."""

import hashlib
from pathlib import Path

import numpy as np
import torch

ORDER = [
    leg + "_" + joint for leg in ("FL", "FR", "RL", "RR") for joint in ("hip", "thigh", "calf")
]
HOME = np.array([0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1, -1.5, -0.1, 1, -1.5])
SCALE = np.array([2, 2, 0.25])
LIMIT = np.array([1.65, 0.7, 1.6], np.float32)
SHA = "3e102d0d5e69aebd25e071bcdd87637596561111f924b160ed5ceb0d5c70f400"


def policy():
    path = Path("assets/go2_cts_150k.pt")
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected TorchScript file")
    return torch.jit.load(str(path), map_location="cpu").eval()


def observation(q, v, rot, command, last):
    return np.concatenate(
        (0.25 * v[3:6], -rot[2], SCALE * command, q[7:] - HOME, 0.05 * v[6:], last)
    ).astype(np.float32)
