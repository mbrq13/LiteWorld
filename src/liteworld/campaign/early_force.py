"""Test whether early scheduled push-recovery authority is learnable."""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from liteworld.campaign.authority import collect
from liteworld.campaign.physics import FIXED
from liteworld.campaign.pilot import (
    choose,
    effects,
    fit_one,
    inferred,
    load_dataset,
    nominal_effect,
    random_match,
    selected,
    split_records,
    threshold,
)
from liteworld.campaign.screen import CONTROLLERS, table
from liteworld.campaign.statistics import SEEDS
from liteworld.campaign.watchdog import persist

TRAIN = 115
VALID = 116
LEVELS = (170, 185, 200)
PROBE = 82


def acquire(output, workers):
    tasks = {}
    for split in (TRAIN, VALID):
        folder = output / str(split)
        folder.mkdir(exist_ok=True)
        for family, count, levels, offset in (("force", 48, LEVELS, 0), ("sham", 32, (0,), 10000)):
            for i in range(0, count, 8):
                keys = [
                    (split * 1_000_000 + offset + j, levels[j % len(levels)])
                    for j in range(i, i + 8)
                ]
                for controller in CONTROLLERS:
                    output_path = folder / f"{controller}.{family}.{i:04}.json"
                    tasks[output_path] = (controller, family, keys, FIXED, "development", PROBE)
    count = sum(path.exists() for path in tasks)
    persist(output / "progress.json", {"count": count, "total": len(tasks)})
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(collect, *job): p for p, job in tasks.items() if not p.exists()}
        for future in as_completed(futures):
            trials = future.result()
            path = futures[future]
            controller, family, draws, actions, _, _ = tasks[path]
            if [(r["controller"], r["family"], r["key"], r["level"]) for r in trials] != [
                (controller, family, key, level) for key, level in draws
            ]:
                raise ValueError(f"Invalid collected schedule: {path}")
            for row in trials:
                expected = actions[:1] if row["early"] else actions
                if tuple(b["action"] for b in row["branches"]) != expected:
                    raise ValueError(f"Incomplete branches: {path}")
            persist(path, trials)
            count += 1
            persist(output / "progress.json", {"count": count, "total": len(tasks)})
    return count


def fit_and_score(output):
    torch.set_num_threads(1)
    rows, branches, tensors = load_dataset(output / str(TRAIN), FIXED)
    test, test_branches, test_inputs = load_dataset(output / str(VALID), FIXED)
    t = [r["family"] == "force" and not r["early"] for r in rows]
    train = tuple(tensor[t] for tensor in tensors)
    constant = int(train[2].mean(0).argmax())
    nominal_choice = np.zeros(len(test), dtype=int)
    live_mask = np.array([not r["early"] for r in test], dtype=bool)
    # The constant comparator is applied on the same scheduled probe, including sham.
    cl = np.where(live_mask, constant, 0)
    controls = {
        "frozen": nominal_choice,
        "constant": cl,
        "oracle": np.array(
            [
                max(range(len(b)), key=lambda i: (b[i]["success"], b[i]["return"]))
                for b in test_branches
            ]
        ),
    }
    results = {
        label: dict.fromkeys(SEEDS, selected(a, test, test_branches))
        for label, a in controls.items()
    }
    progress = output / "fit_progress.json"
    for index, objective in enumerate(("paired", "risk", "absolute")):
        results[objective] = {}
        for n, seed in enumerate(SEEDS, start=1):
            model = fit_one(
                train,
                output,
                (objective, "behavior", None),
                seed,
                progress,
                index * len(SEEDS) + n,
                9,
            )
            calibration = inferred(model, tensors)
            cutoff = threshold(rows, calibration, 0.30)
            action = choose(inferred(model, test_inputs), test, cutoff)
            results[objective][seed] = selected(action, test, test_branches)
            if objective == "paired":
                margin_choices = choose(calibration, rows, cutoff)
                draws = random_match(margin_choices, rows, test, seed)
                results.setdefault("frequency", {})[seed] = selected(draws, test, test_branches)
    frozen = split_records(results["frozen"])
    sham = split_records(results["frozen"], sham=True)
    report = {}
    for label, arm in results.items():
        caused = split_records(arm)
        report[label] = {
            "recovery": effects(caused, frozen),
            "nominal": nominal_effect(split_records(arm, sham=True), sham),
            "coverage": float(np.mean([r["action"] != 0 for s in SEEDS for r in caused[s]])),
        }
    report["paired_vs_risk"] = effects(
        split_records(results["paired"]), split_records(results["risk"])
    )
    report["paired_vs_frequency"] = effects(
        split_records(results["paired"]), split_records(results["frequency"])
    )
    persist(output / "early_force.json", {"effects": report, "constant": FIXED[constant]})
    table(
        output / "decisions.csv",
        [
            {"arm": label, "seed": seed, **r}
            for label, arm in results.items()
            for seed in SEEDS
            for r in arm[seed]
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    acquire(args.output, args.workers)
    fit_and_score(args.output)


if __name__ == "__main__":
    main()
