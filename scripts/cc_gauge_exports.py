#!/usr/bin/env python3
"""Audit the actual public TorchScript exports with two deterministic CPU forwards."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

from liteworld.cc import gauge

HF_REV = "d1f19f0a486e171c327d8c3da2d31dba294e6586"
HF = "https://huggingface.co/wty-yy/go2_rl_gym_data/resolve/" + HF_REV + "/"
FILES = {
    "cts103.5": (
        "go2_cts_vanilla2_103.5k_0.5786/policy.pt",
        "3c96d70508aa3a88a633d0a36e36dead30ba8e755e765d23ef19d05dee4a90f2",
    ),
    "him21": (
        "go2_him_21k_0.5379.pt",
        "2576a920825e2c2c1a67f3af30281acdd293a2fcc8dea1d654e12de974638096",
    ),
    "dreamwaq119.5": (
        "go2_dwaq_119.5k_0.5054.pt",
        "e3ad341d73d5cf0222a04aee93973c3065951ce3b14133ca524088a702cdcac9",
    ),
    "moe137_hf": (
        "go2_moe_cts_137000_0.6713/policy.pt",
        "2206659a6a23886446dcfc05d86888d6cdc9b8a4e31f44cbbc4e2d17ba3d6ead",
    ),
    "lab82.5": (
        "go2_rl_lab/2026-10-13_15-35-09_mixed1.3.2resume_82.5k_0.6929/exported/policy.pt",
        "bde5210a8114aa08bb0c611e49def1482faa1b2441673e5681374c30b935e32e",
    ),
}


def probe(path):
    import torch

    model = torch.jit.load(path, map_location="cpu").eval()
    first = torch.linspace(-0.5, 0.5, 45)[None]
    second = first + 0.2

    def forward(frame):
        result = model(frame)
        return result[0] if isinstance(result, tuple) else result

    with torch.no_grad():
        model.reset()
        start = forward(first)
        end = forward(second)
        if end.shape != (1, 12) or not torch.isfinite(end).all():
            raise ValueError(f"Invalid actions in {path}")
        if hasattr(model, "history"):
            history = model.history
            if torch.equal(history[:, -2:], torch.stack([first, second], dim=1)):
                order = "oldest first"
            elif torch.equal(history[:, :2], torch.stack([second, first], dim=1)):
                order = "newest first"
            else:
                raise ValueError(f"Unexpected frame layout in {path}")
        else:
            history = model.obs_history
            order = "oldest first per feature group"
            blocks = history.split([width * model.history_len for width in model.feature_dims], 1)
            for block, x, y in zip(
                blocks, first.split(model.feature_dims, 1), second.split(model.feature_dims, 1)
            ):
                if not torch.equal(block[:, -2 * x.size(1) :], torch.cat([x, y], dim=1)):
                    raise ValueError(f"Unexpected block layout in {path}")
        model.reset()
        reset = model.history if hasattr(model, "history") else model.obs_history
        if reset.count_nonzero() or not torch.equal(forward(first), start):
            raise ValueError(f"Reset mismatch in {path}")
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "signature": "forward(" + str(model.forward.schema).split(" self, ")[-1],
        "history_shape": list(history.shape),
        "order": order,
        "normalizers": {n: m.original_name for n, m in model.named_children() if "normalizer" in n},
        "estimator": model.estimator.original_name if hasattr(model, "estimator") else None,
        "flags": {n: getattr(model, n) for n in ("_is_dwaq", "_is_him") if hasattr(model, n)},
        "first_action": start[0].tolist(),
        "exact_reset_replay": True,
    }


def main():
    os.environ.update(
        CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    root = Path(".cache/cf/RoboGauge")
    gauge.check_tree(root)
    exports = {}
    for name, (_, filename) in gauge.MODELS.items():
        path = root / "resources/models/go2" / filename
        exports[name] = {"path": str(path.relative_to(root)), **probe(path)}
    for name, (filename, expected) in FILES.items():
        path = Path(".cache/cc_gauge/hf") / filename
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["curl", "-fsSL", "--retry", "2", HF + filename, "-o", str(path)], check=True
            )
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Rejected unexpected bytes in {path}")
        exports[name] = {"path": HF + filename, **probe(path)}
    print(json.dumps({"robogauge": gauge.REVISION, "exports": exports}, indent=2))


if __name__ == "__main__":
    main()
