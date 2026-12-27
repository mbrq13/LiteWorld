"""Calibration sweep for the next matched Go2 benchmark."""

import argparse
import csv
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from liteworld.campaign.watchdog import persist, read
from liteworld.cc.sim import Sim

GRID = {
    "force": (95, 125, 155, 185, 220),
    "actuator": (0.45, 0.55, 0.65, 0.72, 0.79),
    "payload": (6, 10, 14, 18, 22),
    "friction": (0.5, 0.75, 0.90, 0.97, 0.995),
}
CONTROLLERS = ("cts", "moe")
SEED_BLOCK = 101_000_000
PROBE = 90
SHORT = 145
END = 205


@lru_cache(maxsize=2)
def simulator(controller):
    torch.set_num_threads(1)
    return Sim(controller)


def setup(sim, family, level, seed, distribution="development"):
    sim.reset(family, level, seed)
    rng = np.random.default_rng(seed)
    sim._trial.onset = int(rng.integers(61, 80))
    bounds = (0.9, 1.0) if distribution == "speed" else (0.5, 0.88)
    sim._trial.speed = float(rng.uniform(*bounds))
    sim._trial.bearing = float(rng.uniform(0.0, 2 * np.pi))


def run_cell(family, level, controller, count):
    sim = simulator(controller)
    rows = []
    for index in range(count):
        seed = SEED_BLOCK + list(GRID).index(family) * 10_000 + index
        setup(sim, family, level, seed)
        sim.run(PROBE)
        early = sim.metrics()["fall"] >= 0
        sim.run(END)
        metrics = sim.metrics()
        rows.append(
            {
                "family": family,
                "level": level,
                "controller": controller,
                "key": seed,
                "early": int(early),
                "progress_m": float(sim.data.qpos[0]),
                **metrics,
            }
        )
    return rows


def table(path, rows):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def render_summary(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["family"], row["level"], row["controller"]), []).append(row)
    return [
        {
            "family": family,
            "level": level,
            "controller": controller,
            "n": len(group),
            **{
                field: float(np.mean([r[field] for r in group]))
                for field in ("success", "early", "survival", "error", "progress_m", "energy")
            },
        }
        for (family, level, controller), group in groups.items()
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.count <= 500 or args.workers < 1:
        parser.error("Expected 1–500 keys and at least one worker")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "count": args.count,
        "seed_block": SEED_BLOCK,
        "grid": GRID,
        "controllers": CONTROLLERS,
        "probe": PROBE,
        "end": END,
    }
    if read(output / "manifest.json", json.loads(json.dumps(manifest))) != json.loads(
        json.dumps(manifest)
    ):
        raise ValueError("Cannot reuse a calibration directory with a different design")
    persist(output / "manifest.json", manifest)
    start = time.monotonic()
    tasks = [
        (family, level, policy)
        for family, levels in GRID.items()
        for level in levels
        for policy in CONTROLLERS
    ]
    shards = {job: output / f"{job[0]}.{job[1]}.{job[2]}.json" for job in tasks}
    completed = sum(path.exists() for path in shards.values())
    persist(
        output / "progress.json",
        {"count": completed * args.count, "total": len(tasks) * args.count},
    )
    before = completed
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
        pending = {
            pool.submit(run_cell, *job, args.count): job
            for job in tasks
            if not shards[job].exists()
        }
        for future in as_completed(pending):
            persist(shards[pending[future]], future.result())
            completed += 1
            elapsed = time.monotonic() - start
            persist(
                output / "progress.json",
                {
                    "count": completed * args.count,
                    "total": len(tasks) * args.count,
                    "metrics": {"trials_per_second": (completed - before) * args.count / elapsed},
                },
            )
    rows = [row for job in tasks for row in read(shards[job])]
    table(output / "trials.csv", rows)
    table(output / "summary.csv", render_summary(rows))


if __name__ == "__main__":
    main()
