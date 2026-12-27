"""Explore whether measured response or simulator-only push direction predicts useful pulses."""

import argparse
from pathlib import Path

import numpy as np
import torch

from liteworld.campaign.physics import FIXED
from liteworld.campaign.pilot import (
    choose,
    effects,
    load_dataset,
    selected,
    split_records,
    threshold,
)
from liteworld.campaign.statistics import SEEDS
from liteworld.campaign.watchdog import persist


def fit_features(train, seed):
    x, target = train
    rng = np.random.default_rng(seed)
    rows = rng.integers(len(x), size=len(x))
    x, target = x[rows], target[rows]
    center, scale = x.mean(0), np.maximum(x.std(0), 0.03)
    features = np.column_stack([np.clip((x - center) / scale, -6, 6), np.ones(len(x))])
    weights = np.linalg.solve(
        features.T @ features + 24 * np.eye(features.shape[1]), features.T @ target
    )
    return center, scale, weights


def score(model, x):
    center, scale, weights = model
    p = np.column_stack([np.clip((x - center) / scale, -6, 6), np.ones(len(x))]) @ weights
    p[:, 0] = 0
    return p


def histories(rows, tensor, kind):
    x = tensor[0].numpy()
    last = x[:, -1, :]
    if kind == "current":
        return last
    change = x[:, -5:, :].mean(1) - x[:, :5, :].mean(1)
    if kind == "history":
        return np.concatenate((last, change), axis=1)
    privileged = []
    for row in rows:
        rng = np.random.default_rng(row["key"])
        rng.integers(61, 80)
        rng.uniform(0.5, 0.88)
        bearing = rng.uniform(0, 2 * np.pi)
        level = row["level"] / 185
        privileged.append((level * np.cos(bearing), level * np.sin(bearing), level))
    return np.concatenate((last, change, privileged), axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train_rows, _, train = load_dataset(args.run / "115", FIXED)
    val_rows, val_outcomes, val = load_dataset(args.run / "116", FIXED)
    baseline = split_records(
        dict.fromkeys(SEEDS, selected(np.zeros(len(val_rows), dtype=int), val_rows, val_outcomes))
    )
    available = np.array([r["family"] == "force" and not r["early"] for r in train_rows])
    returns = train[2].numpy()
    targets = returns - returns[:, :1]
    results = {}
    for kind in ("current", "history", "privileged"):
        x = histories(train_rows, train, kind)
        z = histories(val_rows, val, kind)
        records = {}
        for seed in SEEDS:
            model = fit_features((x[available], targets[available]), seed)
            cutoff = threshold(train_rows, score(model, x), 0.30)
            choices = choose(score(model, z), val_rows, cutoff)
            records[seed] = selected(choices, val_rows, val_outcomes)
        perturbations = split_records(records)
        results[kind] = {
            "recovery": effects(perturbations, baseline),
            "coverage": float(np.mean([r["action"] != 0 for s in SEEDS for r in perturbations[s]])),
            "nominal_activity": sum(
                r["action"] != 0 for s in SEEDS for r in split_records(records, sham=True)[s]
            ),
        }
    persist(args.output, results)


if __name__ == "__main__":
    main()
