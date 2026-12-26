"""Compare a second local optimization run with the frozen models and numerical outputs."""

import hashlib
from pathlib import Path

import torch

from liteworld.cf.data import OUT, RUN, write
from liteworld.v2.diagnostics import table


def check(root):
    root = Path(root)
    rows = []
    for p in sorted(RUN.glob("*.pt")):
        if p.name.endswith(".last.pt"):
            continue
        original, replay = [
            torch.load(q, map_location="cpu", weights_only=True) for q in (p, root / p)
        ]
        err = max(
            float((weight - replay["state"][k]).abs().max())
            for k, weight in original["state"].items()
        )
        scale = (
            (
                torch.tensor(original["cal"], dtype=torch.float64)
                - torch.tensor(replay["cal"], dtype=torch.float64)
            )
            .abs()
            .max()
            .item()
        )
        rows.append(
            dict(
                checkpoint=p.name,
                epoch=original["epoch"],
                repeated_epoch=replay["epoch"],
                max_state_diff=err,
                max_calibration_diff=scale,
            )
        )
    table(OUT / "repeat_models.csv", rows)
    files = {}
    for name in (
        "test_choice.csv",
        "test_risk.csv",
        "test_branches.csv",
        "test_selected.csv",
        "allocation.csv",
        "val_choice.csv",
        "val_risk.csv",
        "val_selected.csv",
    ):
        p = OUT / name
        files[name] = [hashlib.sha256(q.read_bytes()).hexdigest() for q in (p, root / p)]
    write(OUT / "repeat_tables.json", files)
    print(
        sum(r["max_state_diff"] == 0 for r in rows),
        len(rows),
        sum(a == b for a, b in files.values()),
        len(files),
    )
