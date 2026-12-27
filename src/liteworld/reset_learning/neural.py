"""Compact stopping models at one locked uniform query budget."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from liteworld.campaign.screen import table
from liteworld.campaign.statistics import SEEDS, paired_effect
from liteworld.campaign.watchdog import persist

from .acquisition import ReplayPool, acquire
from .diagnostic import STRATA, data, select
from .objectives import loss, scores, width
from .sim import DURATIONS, POLICIES

ARMS = (
    ("mlp", "delta"),
    ("gru", "delta"),
    ("tcn", "delta"),
    ("mlp", "joint"),
    ("mlp", "marginal"),
    ("current", "delta"),
)
BUDGET = 96
UPDATES = 160


class Network(nn.Module):
    def __init__(self, architecture, objective):
        super().__init__()
        self.arch = architecture
        self.register_buffer("mean", torch.zeros(45))
        self.register_buffer("scale", torch.ones(45))
        if architecture == "gru":
            self.encoder = nn.GRU(45, 32, batch_first=True)
        elif architecture == "tcn":
            self.encoder = nn.Sequential(
                nn.Conv1d(45, 32, 3, padding=1),
                nn.GELU(),
                nn.Conv1d(32, 32, 3, padding=2, dilation=2),
                nn.GELU(),
            )
        else:
            self.encoder = nn.Sequential(
                nn.Linear(45 if architecture == "current" else 90, 32), nn.GELU()
            )
        self.head = nn.Sequential(nn.Linear(33, 32), nn.GELU(), nn.Linear(32, width(objective, 2)))

    def forward(self, history, stage):
        x = ((history - self.mean) / self.scale).clamp(-6, 6)
        if self.arch == "gru":
            z = self.encoder(x)[0][:, -1]
        elif self.arch == "tcn":
            z = self.encoder(x.transpose(1, 2))[:, :, -1]
        elif self.arch == "mlp":
            z = self.encoder(torch.cat((x[:, -1], x[:, -4:].mean(1) - x[:, :4].mean(1)), dim=1))
        else:
            z = self.encoder(x[:, -1])
        return self.head(torch.cat((z, stage[:, None]), dim=1))


def fit(batches, seed, spec, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Network(*spec).to(device)
    h = np.concatenate([p.histories for p in batches]).reshape(-1, 10, 45)
    outcomes = np.concatenate(
        [np.stack((p.release, p.continue_), axis=-1) for p in batches]
    ).reshape(-1, 2)
    live = np.concatenate([p.eligible for p in batches]).ravel()
    stage = np.tile([0, 1], len(h) // 2)
    x, y, s = [
        torch.tensor(a[live], device=device, dtype=torch.float32) for a in (h, outcomes, stage)
    ]
    std, mean = torch.std_mean(x, dim=(0, 1), correction=0)
    model.mean.copy_(mean)
    model.scale.copy_(std.clamp_min(0.03))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    curve = []
    for step in range(UPDATES):
        ix = torch.as_tensor(rng.integers(len(x), size=64), device=device)
        optimizer.zero_grad()
        value = loss(model(x[ix], s[ix]), y[ix], spec[1])
        value.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 10 == 0 or step == UPDATES - 1:
            curve.append([step + 1, float(value.detach())])
    if device == "cuda":
        torch.cuda.synchronize()
    return model.cpu().eval(), optimizer.state_dict(), curve, rng.bit_generator.state


@torch.inference_mode()
def predictions(model, rows, kind):
    history = torch.tensor(np.asarray([r["history"][1:] for r in rows]), dtype=torch.float32)
    return (
        scores(model(history.reshape(-1, 10, 45), torch.arange(2).repeat(len(rows)).float()), kind)[
            :, 1
        ]
        .numpy()
        .reshape(-1, 2)
    )


def run(root, device):
    training = data(root / "train")
    panels = {s: data(root / s) for s in ("validation", "nominal", "ood")}
    query = {seed: acquire(ReplayPool(training), "uniform", seed, BUDGET) for seed in SEEDS}
    output = root / "neural"
    output.mkdir(exist_ok=True)
    epochs, rows, results = [], [], {}
    for spec in ARMS:
        name = ".".join(spec)
        for seed in SEEDS:
            clock = time.monotonic()
            model, opt, curve, rng = fit(query[seed], seed, spec, device)
            checkpoint = output / f"{name}.{seed}.pt"
            tmp = checkpoint.with_suffix(".tmp")
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": opt,
                    "cpu_rng": torch.get_rng_state(),
                    "sampling_rng": json.dumps(rng),
                    "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
                    "seed": seed,
                    "arm": spec,
                    "updates": UPDATES,
                    "keys": np.concatenate([p.selected for p in query[seed]]).tolist(),
                },
                tmp,
            )
            tmp.replace(checkpoint)
            latency = []
            example = panels["validation"][:1]
            for _ in range(30):
                start = time.perf_counter_ns()
                predictions(model, example, spec[1])
                latency.append((time.perf_counter_ns() - start) / 1e6)
            for step, value in curve:
                epochs.append(
                    dict(
                        arm=name,
                        seed=seed,
                        step=step,
                        loss=value,
                        wall_s=time.monotonic() - clock,
                        device=device,
                    )
                )
            for split, panel in panels.items():
                for row, pred in zip(panel, predictions(model, panel, spec[1])):
                    chosen = select(row, pred)
                    value = row["outcomes"][chosen]
                    rows.append(
                        dict(
                            arm=name,
                            seed=seed,
                            split=split,
                            key=row["key"],
                            policy=row["policy"],
                            stratum="nominal"
                            if split == "nominal"
                            else STRATA[len(row["scenario"]["joints"])],
                            duration=DURATIONS[chosen],
                            success=value["success"],
                            fixed=row["outcomes"][3]["success"],
                            frozen=row["outcomes"][0]["success"],
                            cost_ticks=value["intervention_ticks"],
                        )
                    )
            persist(
                output / "progress.json",
                {
                    "count": len(epochs) // len(curve),
                    "total": len(ARMS) * len(SEEDS),
                    "metrics": {
                        "loss": curve[-1][1],
                        **{
                            f"latency_p{p}_ms": float(np.percentile(latency[5:], p))
                            for p in (50, 95, 99)
                        },
                    },
                },
            )
        results[name] = {}
        for split in panels:
            scored = [r for r in rows if r["arm"] == name and r["split"] == split]
            manifest = {r["key"]: r["stratum"] for r in scored}
            results[name][split] = {
                base: paired_effect(
                    manifest,
                    POLICIES,
                    [(r["key"], r["policy"], r["seed"], r["success"], r[base]) for r in scored],
                )
                for base in ("fixed", "frozen")
            }
    table(output / "curves.csv", epochs)
    table(output / "episodes.csv", rows)
    persist(output / "effects.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.root, args.device)


if __name__ == "__main__":
    main()
