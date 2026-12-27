"""Compare CPU and CUDA fit time using the same capped training data."""

import json
import time
from pathlib import Path

import torch

from liteworld.campaign import learning
from liteworld.campaign.physics import FIXED
from liteworld.campaign.pilot import load_dataset


def main():
    torch.set_num_threads(1)
    rows, _, tensors = load_dataset(Path("runs/cda/pilot/train"), FIXED)
    ready = [not r["early"] for r in rows]
    inputs = tuple(tensor[ready] for tensor in tensors)
    profile = {}
    for device in ("cpu", "cuda"):
        if device == "cuda" and not torch.cuda.is_available():
            continue
        settings = dict(context="behavior", objective="paired", seed=11, device=device)
        learning.fit(*inputs, **settings, steps=5)
        durations = []
        for _ in range(3):
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            model = learning.fit(*inputs, **settings, steps=160)
            if device == "cuda":
                torch.cuda.synchronize()
            durations.append(time.perf_counter() - start)
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                raise ValueError("Nonfinite benchmark weights")
        profile[device] = {
            "seconds": durations,
            "peak_vram_bytes": (torch.cuda.max_memory_allocated() if device == "cuda" else None),
        }
    print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()
