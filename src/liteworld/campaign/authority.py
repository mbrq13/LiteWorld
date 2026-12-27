"""Evaluate one correction against matched frozen continuation."""

import argparse
import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from liteworld.campaign.physics import FIXED, SHAPED, ClippedSim
from liteworld.campaign.screen import CONTROLLERS, END, PROBE, SHORT, setup, table
from liteworld.campaign.watchdog import persist, read


@lru_cache(maxsize=2)
def simulator(controller):
    torch.set_num_threads(1)
    return ClippedSim(controller)


def intervene(sim, action, end, probe=PROBE):
    name, _, duration = action.partition(":")
    if not duration:
        sim.pulse(end, name)
        return
    sim.pulse(probe + 1, name)
    sim._trial.until = probe + int(duration)
    sim.run(end)


def collect(controller, family, draws, actions, distribution):
    sim = simulator(controller)
    rows = []
    for key, level in draws:
        setup(sim, family, level, key, distribution)
        sim.run(PROBE)
        snapshot = sim.snapshot()
        early = sim.metrics()["fall"] >= 0
        history = sim.history()
        branches = []
        for name in actions if not early else actions[:1]:
            sim.restore(snapshot)
            intervene(sim, name, SHORT)
            short = sim.metrics()["success"]
            sim.run(END)
            branches.append(
                {
                    "action": name,
                    "short_success": short,
                    "progress_m": float(sim.data.qpos[0]),
                    **sim.metrics(),
                }
            )
        if draws[0][0] == key:
            setup(sim, family, level, key, distribution)
            sim.run(END)
            if any(sim.metrics()[field] != branches[0][field] for field in sim.metrics()):
                raise RuntimeError(f"No-op continuation changed for {controller}, {key}")
        rows.append(
            {
                "controller": controller,
                "family": family,
                "key": key,
                "level": level,
                "early": int(early),
                "history": history.tolist(),
                "branches": branches,
            }
        )
    return rows


def measures(data, actions):
    selected = []
    for trial in data:
        all_actions = {branch["action"]: branch for branch in trial["branches"]}
        choices = [all_actions[name] for name in actions if name in all_actions]
        baseline = choices[0]
        oracle = max(choices, key=lambda b: (b["success"], b["return"]))
        trained_short = max(choices, key=lambda b: b["short_success"])
        selected.append(
            [baseline["success"], oracle["success"], trained_short["success"], trial["early"]]
        )
    return np.array(selected)


def paired_lower(data, rng, draws=10_000):
    sampled = []
    for group in data:
        ix = rng.integers(len(group), size=(draws, len(group)))
        sampled.append(group[ix].mean(axis=1))
    return float(np.quantile(np.mean(sampled, axis=0), 0.025))


def summarize(rows, design):
    groups = {
        (c, f): [r for r in rows if r["controller"] == c and r["family"] == f]
        for c in CONTROLLERS
        for f in (*design["levels"], "sham")
    }
    result = []
    gates = {}
    libraries = {
        "fixed": FIXED,
        "shaped": FIXED + SHAPED,
        "duration": tuple(design["actions"]),
    }
    for controller in CONTROLLERS:
        preflight = measures(groups[controller, "sham"], ("noop",))
        discrimination = []
        for family in design["levels"]:
            nominal, _, _, early = measures(groups[controller, family], ("noop",)).mean(axis=0)
            if 0.20 <= nominal <= 0.80 and early <= 0.10:
                discrimination.append(family)
        gates[controller] = {
            "preflight": preflight[:, 0].mean(),
            "discriminative_families": discrimination,
            "libraries": {},
        }
        for label, actions in libraries.items():
            delta = []
            for family in design["levels"]:
                trials = groups[controller, family]
                m = measures(trials, actions)
                nominal, oracle, short, early = m.mean(axis=0)
                result.append(
                    {
                        "controller": controller,
                        "family": family,
                        "library": label,
                        "keys": len(trials),
                        "nominal": nominal,
                        "oracle": oracle,
                        "short_choice_full_success": short,
                        "early": early,
                    }
                )
                delta.append(m[:, 1] - m[:, 0])
            lower = paired_lower(delta, np.random.default_rng(9417))
            gain = float(np.mean(delta))
            gates[controller]["libraries"][label] = {
                "gain": gain,
                "lower95": lower,
                "pass": gain >= 0.05 and lower > 0,
            }
    qualified = [
        library
        for library in libraries
        if all(
            d["preflight"] >= 0.9
            and len(d["discriminative_families"]) >= 2
            and d["libraries"][library]["pass"]
            for d in gates.values()
        )
    ]
    return result, {"qualified_libraries": qualified, "controllers": gates}


def run(design_path, output, workers, distribution="development", *, summarize_gate=True):
    raw = design_path.read_bytes()
    design = json.loads(raw)
    if (design["probe"], design["short_end"], design["full_end"]) != (PROBE, SHORT, END):
        raise ValueError("Design schedule incompatible with simulator")
    if tuple(design["actions"][: len(FIXED)]) != FIXED:
        raise ValueError("Expected fixed baseline bank prefix")
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "design.json"
    current = {
        "design_sha256": hashlib.sha256(raw).hexdigest(),
        "distribution": distribution,
        "physics_sha256": hashlib.sha256(
            Path(__file__).with_name("physics.py").read_bytes()
        ).hexdigest(),
    }
    if read(marker, current) != current:
        raise ValueError("An output directory is bound to one authority design")
    persist(marker, current)
    tasks = {}
    for index, (family, levels) in enumerate({**design["levels"], "sham": [0]}.items()):
        sham = family == "sham"
        count = design["preflight_keys"] if sham else design["keys_per_family"]
        offset = design["preflight_split"] if sham else design["split"]
        actions = (
            ("noop",) if sham and not design.get("sham_branches") else tuple(design["actions"])
        )
        for i in range(0, count, 8):
            draws = [
                (offset * 1_000_000 + index * 10_000 + j, levels[j % len(levels)])
                for j in range(i, min(i + 8, count))
            ]
            for controller in CONTROLLERS:
                path = output / f"{controller}.{family}.{i:04}.json"
                tasks[path] = (controller, family, draws, actions, distribution)
    total = sum(len(job[2]) for job in tasks.values())
    done = sum(len(job[2]) for path, job in tasks.items() if path.exists())
    persist(output / "progress.json", {"count": done, "total": total})
    start = time.monotonic()
    initial = done
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        pending = {
            pool.submit(collect, *job): path for path, job in tasks.items() if not path.exists()
        }
        for future in as_completed(pending):
            trials = future.result()
            persist(pending[future], trials)
            done += len(trials)
            persist(
                output / "progress.json",
                {
                    "count": done,
                    "total": total,
                    "metrics": {"trials_per_second": (done - initial) / (time.monotonic() - start)},
                },
            )
    if summarize_gate:
        rows = [r for path in tasks for r in read(path)]
        summary, gates = summarize(rows, design)
        table(output / "summary.csv", summary)
        persist(output / "gates.json", gates)
        print(json.dumps(gates, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.design, args.output, args.workers)


if __name__ == "__main__":
    main()
