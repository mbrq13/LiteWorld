"""Budgeted acquisition with auditable, pickle-free simulator resets."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from liteworld.campaign.watchdog import persist, read
from liteworld.cc.sim import _Snapshot, _Trial

from .sim import DURATIONS, POLICIES, ResetSim, Scenario, matched, scenario

CONFIG = Path("configs/crs_pilot.json")


@lru_cache(maxsize=2)
def simulator(policy):
    torch.set_num_threads(1)
    return ResetSim(policy)


def pack(snapshot, contacts):
    t = snapshot.trial
    record = dict(vars(t))
    for field in ("last", "frames", "tail"):
        record.pop(field)
    record["scenario"] = asdict(t.scenario)
    record["snapshot_controller"] = snapshot.controller
    return (
        snapshot.integration,
        *snapshot.parameters,
        t.last,
        np.asarray(t.frames),
        np.asarray(t.tail),
        np.asarray(contacts).reshape(-1, 3),
        *(snapshot.memory[actor].numpy() for actor in POLICIES),
        json.dumps(record),
    )


def unpack(values, controller):
    integration, mass, friction, gain, last, frames, tail, _, cts, moe, raw = values
    metadata = json.loads(str(raw))
    if metadata.pop("snapshot_controller", controller) != controller:
        raise ValueError("Snapshot controller does not match requested controller")
    t = _Trial(**{k: metadata[k] for k in ("kind", "level", "speed", "onset", "bearing")})
    meta = metadata.pop("scenario")
    meta["joints"] = tuple(meta["joints"])
    meta["push"] = tuple(meta["push"])
    vars(t).update(metadata)
    t.scenario = Scenario(**meta)
    t.last = last.copy()
    t.frames = deque((row.copy() for row in frames), maxlen=9)
    t.tail = deque((tuple(row) for row in tail), maxlen=25)
    return _Snapshot(
        controller,
        t,
        integration,
        (mass, friction, gain),
        {"cts": torch.from_numpy(cts.copy()), "moe": torch.from_numpy(moe.copy())},
    )


def collect_shard(policy, start, count, split):
    sim = simulator(policy)
    snapshots = {}
    rows = []
    for key in range(start, start + count):
        spec = scenario(key, split)

        def save(stage, snap, contacts):
            for idx, value in enumerate(pack(snap, contacts)):
                snapshots[f"{key}_{stage}_{idx}"] = value

        rows.append(matched(sim, spec, save))
    return rows, snapshots


def summarize(rows):
    result = {}
    for policy in ("pooled", *POLICIES):
        selected = [r for r in rows if policy == "pooled" or r["policy"] == policy]
        y = np.array([[b["success"] for b in r["outcomes"]] for r in selected])
        live = np.array([r["eligible"][1:] for r in selected])
        disagreement = (y[:, 1:3] != y[:, 2:]) & live
        fixed = y.mean(0)
        oracle = y[:, 1:].max(1).mean()
        result[policy] = {
            "n": len(y),
            "success": dict(zip(map(str, DURATIONS), fixed.tolist())),
            "oracle_duration": float(oracle),
            "oracle_gain": float(oracle - fixed[1:].max()),
            "disagreement": float(disagreement.sum() / max(live.sum(), 1)),
        }
    return result


def collect(output, split, workers, config_path):
    config = read(config_path)
    output.mkdir(parents=True, exist_ok=True)
    raw = config_path.read_bytes()
    distribution = config.get("distribution", {}).get(split, split)
    lineage = {
        "split": split,
        "config_sha256": hashlib.sha256(raw).hexdigest(),
        "physics_sha256": hashlib.sha256(
            Path(__file__).with_name("sim.py").read_bytes()
        ).hexdigest(),
    }
    if read(output / "manifest.json", lineage) != lineage:
        raise ValueError("Acquisition inputs changed")
    persist(output / "manifest.json", lineage)
    prefix, n = config[split]
    tasks = {
        output / f"{p}.{i:04}.json": (p, prefix * 1_000_000 + i, min(8, n - i), distribution)
        for p in POLICIES
        for i in range(0, n, 8)
    }
    completed = sum(task[2] for path, task in tasks.items() if path.exists())
    start = time.monotonic()
    before = completed
    progress = output / "progress.json"
    persist(progress, {"count": completed, "total": 2 * n})
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        future = {
            pool.submit(collect_shard, *task): path
            for path, task in tasks.items()
            if not path.exists()
        }
        for job in as_completed(future):
            path = future[job]
            rows, snapshots = job.result()
            temporary = path.with_suffix(f".{os.getpid()}.tmp")
            with temporary.open("wb") as f:
                np.savez_compressed(f, **snapshots)
                f.flush()
                os.fsync(f.fileno())
            temporary.replace(path.with_suffix(".npz"))
            persist(path, rows)
            completed += len(rows)
            persist(
                progress,
                {
                    "count": completed,
                    "total": 2 * n,
                    "metrics": {
                        "trials_per_second": (completed - before) / (time.monotonic() - start),
                    },
                },
            )
    rows = []
    files = {}
    for path, (policy, first_key, count, _) in tasks.items():
        shard = read(path)
        if [(r["policy"], r["key"]) for r in shard] != [
            (policy, key) for key in range(first_key, first_key + count)
        ]:
            raise ValueError(f"Invalid shard {path}")
        for item in (path, path.with_suffix(".npz")):
            files[item.name] = hashlib.sha256(item.read_bytes()).hexdigest()
        rows.extend(shard)
    persist(output / "complete.json", {"files": files, "n": len(rows), "summary": summarize(rows)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("calibration", "train", "validation", "nominal", "ood"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    collect(args.output, args.split, args.workers, args.config)


if __name__ == "__main__":
    main()
