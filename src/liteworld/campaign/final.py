"""Evaluate only locked policies on the reserved final scenarios after a passed pilot."""

import argparse
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from liteworld.campaign import authority, learning
from liteworld.campaign.pilot import effects, nominal_effect
from liteworld.campaign.screen import CONTROLLERS, END, PROBE, setup, table
from liteworld.campaign.statistics import SEEDS
from liteworld.campaign.watchdog import persist, read
from liteworld.cc.deploy import Selector as LegacySelector
from liteworld.cc.sim import ACTIONS

SPLITS = {"id": (109, 240), "speed": (110, 64), "nominal": (111, 320)}
DESIGN = Path("configs/cda_authority.json")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(pilot, marker):
    result = read(pilot / "pilot.json")
    if not result or not result["validation_gate"]["passed"]:
        raise ValueError("The final reserve requires a passed independent pilot")
    winner = result["validation_gate"]["candidate"]
    baseline = result["validation_gate"]["comparator"]
    record = {
        "candidate": winner,
        "comparator": baseline,
        "seeds": SEEDS,
        "pilot_sha256": digest(pilot / "pilot.json"),
        "design_sha256": digest(DESIGN),
        "code_sha256": {
            name: digest(Path(__file__).with_name(name))
            for name in (
                "final.py",
                "authority.py",
                "pilot.py",
                "physics.py",
                "screen.py",
                "statistics.py",
            )
        },
        "bank": read(pilot / "pilot_design.json")["bank"],
        "panels": SPLITS,
        "arms": {},
    }
    for label in {winner, baseline}:
        if label == "constant":
            record["arms"][label] = result["constant"]
        elif label.startswith("frequency-"):
            record["arms"][label] = frequency_arm(pilot, result, label, record["bank"])
        elif label not in ("liteworld", "frozen"):
            model = label.rsplit("-", 1)[0]
            record["arms"][label] = [
                {
                    "file": f"{model}.{seed}.pt",
                    "sha256": digest(pilot / f"{model}.{seed}.pt"),
                    "cutoff": result["margins"][f"{label}-{seed}"],
                }
                for seed in SEEDS
            ]
    stable = json.loads(json.dumps(record, sort_keys=True))
    if read(marker, stable) != stable:
        raise ValueError("Final freeze cannot change")
    persist(marker, stable)


def frequency_arm(pilot, result, label, bank):
    from liteworld.campaign.pilot import choose, inferred, load_dataset

    rows, _, tensors = load_dataset(pilot / "margin", bank)
    mode = label.rsplit("-", 1)[1]
    outputs = {}
    for seed in SEEDS:
        path = pilot / f"paired-behavior.{seed}.pt"
        model = get_model(str(path), digest(path), len(bank))
        choices = choose(
            inferred(model, tensors), rows, result["margins"][f"paired-behavior-{mode}-{seed}"]
        )
        outputs[str(seed)] = {
            c: choices[
                [r["controller"] == c and r["family"] != "sham" and not r["early"] for r in rows]
            ].tolist()
            for c in CONTROLLERS
        }
    return outputs


@lru_cache(maxsize=16)
def get_model(filename, expected, actions):
    path = Path(filename)
    if digest(path) != expected:
        raise ValueError("Final model digest changed")
    objective, context, *_ = path.name.split(".")[0].split("-")
    model = learning.Selector(actions, context, objective)
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval()


@lru_cache(maxsize=3)
def old_selector(seed):
    return LegacySelector(seed)


@torch.inference_mode()
def action(pilot, record, label, seed, history, controller, key):
    bank = record["bank"]
    if label == "frozen":
        return 0
    if label == "liteworld":
        return bank.index(ACTIONS[old_selector(seed)(history, controller)])
    configured = record["arms"][label]
    if label == "constant":
        return bank.index(configured)
    if label.startswith("frequency-"):
        population = configured[str(seed)][controller]
        generator = np.random.default_rng([key, seed, CONTROLLERS.index(controller)])
        return int(generator.choice(population)) if population else 0
    ckpt = configured[SEEDS.index(seed)]
    model = get_model(str(pilot / ckpt["file"]), ckpt["sha256"], len(bank))
    logits = model(torch.from_numpy(history)[None], torch.tensor([CONTROLLERS.index(controller)]))
    score, winner = logits[0].max(0)
    return int(winner) if score > ckpt["cutoff"] else 0


def collect(pilot, record, distribution, controller, family, keys):
    sim = authority.simulator(controller)
    arms = list(dict.fromkeys(("frozen", "liteworld", record["candidate"], record["comparator"])))
    output = []
    for key, level in keys:
        setup(sim, family, level, key, distribution)
        sim.run(PROBE)
        snap = sim.snapshot()
        early = sim.metrics()["fall"] >= 0
        h = sim.history()
        choices = {
            (label, seed): (0 if early else action(pilot, record, label, seed, h, controller, key))
            for label in arms
            for seed in SEEDS
        }
        scores = {}
        for i in sorted(set(choices.values())):
            sim.restore(snap)
            authority.intervene(sim, record["bank"][i], END)
            scores[i] = {**sim.metrics(), "progress_m": float(sim.data.qpos[0])}
        for (label, seed), i in choices.items():
            output.append(
                {
                    "label": label,
                    "seed": seed,
                    "key": key,
                    "controller": controller,
                    "family": family,
                    "action": i,
                    "early": int(early),
                    **scores[i],
                }
            )
    return output


def analyze(output, split, rows, record):
    by_arm = {}
    for row in rows:
        by_arm.setdefault(row["label"], {s: [] for s in SEEDS})[row["seed"]].append(row)
    baseline = by_arm["frozen"]
    candidate = by_arm[record["candidate"]]
    if split == "nominal":
        summary = nominal_effect(candidate, baseline)
        summary["counts"] = {
            label: sum(r["action"] != 0 for rs in arm.values() for r in rs)
            for label, arm in by_arm.items()
        }
    else:
        summary = {
            label: {
                metric: effects(arm, baseline, metric)
                for metric in ("success", "survival", "error", "energy", "progress_m")
            }
            for label, arm in by_arm.items()
        }
        summary["competitive"] = effects(candidate, by_arm[record["comparator"]])
        summary["counts"] = {
            label: sum(r["action"] != 0 for rs in arm.values() for r in rs)
            for label, arm in by_arm.items()
        }
    persist(output / f"{split}.json", summary)
    table(output / f"{split}.csv", rows)
    return summary


def run(pilot, output, workers, freeze_only):
    output.mkdir(exist_ok=True, parents=True)
    marker = output / "release_lock.json"
    if not freeze_only and not marker.is_file():
        raise ValueError("Write and review the final lock before opening final splits")
    freeze(pilot, marker)
    if freeze_only:
        return
    record = read(marker)
    design = read(DESIGN)
    tasks = {}
    for split, (prefix, count) in SPLITS.items():
        families = {"sham": [0]} if split == "nominal" else design["levels"]
        for index, (family, levels) in enumerate(
            families.items(), start=4 if split == "nominal" else 0
        ):
            for start in range(0, count, 8):
                keys = [
                    (prefix * 1_000_000 + index * 10_000 + i, levels[i % len(levels)])
                    for i in range(start, min(start + 8, count))
                ]
                for controller in CONTROLLERS:
                    path = output / f"{split}.{controller}.{family}.{start:04}.json"
                    tasks[path] = (pilot, record, split, controller, family, keys)
    completed = sum(path.exists() for path in tasks)
    persist(output / "progress.json", {"count": completed, "total": len(tasks)})
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futures = {
            pool.submit(collect, *args): path for path, args in tasks.items() if not path.exists()
        }
        for future in as_completed(futures):
            persist(futures[future], future.result())
            completed += 1
            persist(output / "progress.json", {"count": completed, "total": len(tasks)})
    report = {
        split: analyze(
            output,
            split,
            [r for p in tasks if p.name.startswith(split + ".") for r in read(p)],
            record,
        )
        for split in SPLITS
    }
    id_results = report["id"][record["candidate"]]["success"]
    passed = (
        id_results["pooled"]["mean"] >= 0.05
        and id_results["pooled"]["lo"] > 0
        and min(id_results["pooled"]["by_seed"].values()) >= 0
        and all(v["lo"] > 0 for v in id_results["by_controller"].values())
        and report["id"]["competitive"]["pooled"]["lo"] > 0
        and report["nominal"]["passed"]
    )
    persist(
        output / "verdict.json",
        {"passed": passed, "candidate": record["candidate"], "lock_sha256": digest(marker)},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.pilot, args.output, args.workers, args.freeze_only)


if __name__ == "__main__":
    main()
