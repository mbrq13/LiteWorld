"""Equal-count pilots for matched release versus continue acquisition."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np

from liteworld.campaign.screen import table
from liteworld.campaign.statistics import SEEDS, paired_effect
from liteworld.campaign.watchdog import persist, read

from .acquisition import STRATEGIES, ReplayPool, acquire, features, matched_cap
from .sim import DURATIONS, POLICIES

BUDGETS = (24, 48, 96)
REFERENCE = 45
STRATA = {6: "two_legs", 12: "global"}
TAIL_CAP = 550_000


def data(path):
    marker = read(path / "complete.json")
    manifest = read(path / "manifest.json")
    cfg = next(
        (
            p
            for p in Path("configs").glob("crs_*.json")
            if hashlib.sha256(p.read_bytes()).hexdigest() == manifest["config_sha256"]
        ),
        None,
    )
    if cfg is None:
        raise ValueError(f"Unknown acquisition design: {path}")
    prefix, count = read(cfg)[manifest["split"]]
    expected = {(prefix * 1_000_000 + i, actor) for i in range(count) for actor in POLICIES}
    rows = []
    for name, digest in marker["files"].items():
        blob = (path / name).read_bytes()
        if hashlib.sha256(blob).hexdigest() != digest:
            raise ValueError(f"Wrong digest: {path / name}")
        if name.endswith(".json"):
            rows += read(path / name)
    if (
        len(rows) != marker["n"]
        or len(rows) != len(expected)
        or {(r["key"], r["policy"]) for r in rows} != expected
    ):
        raise ValueError("Incomplete scenario panel")
    for row in rows:
        if np.shape(row["history"]) != (3, 10, 45) or len(row["outcomes"]) != 4:
            raise ValueError(f"Invalid branch structure: {row['key']}")
        for branch in row["outcomes"]:
            # Early acquisition revisions logged the inherited sham clock.
            # The scenario schedule held the physical fault onset throughout.
            branch["onset"] = row["scenario"]["onset"]
    return rows


def feature_matrix(histories, current=False):
    raw = np.asarray(histories)
    x = raw[..., -1, :] if current else features(raw)
    return np.concatenate(
        (x, np.broadcast_to(np.arange(2)[None, :, None], (len(x), 2, 1))), axis=-1
    )


def train(batches, variant):
    history = np.concatenate([p.histories for p in batches])
    release = np.concatenate([p.release for p in batches])
    cont = np.concatenate([p.continue_ for p in batches])
    eligible = np.concatenate([p.eligible for p in batches]).ravel()
    current = variant == "current"
    x = feature_matrix(history, current).reshape(len(eligible), -1)[eligible]
    y = (cont - release).ravel()[eligible]
    center, scale = x.mean(0), np.maximum(x.std(0), 0.03)
    x = np.column_stack((np.clip((x - center) / scale, -6, 6), np.ones(len(x))))
    penalty = 32 * np.eye(x.shape[1])
    if variant == "marginal":
        target = np.stack((release, cont), axis=-1).reshape(-1, 2)[eligible]
    elif variant == "risk":
        target = (1 - release).ravel()[eligible]
    elif variant == "joint":
        target = np.eye(4)[(2 * release + cont).ravel()[eligible]]
    else:
        target = y
    weights = np.concatenate([np.repeat(1 / p.probabilities, 4) for p in batches])[eligible]
    weights = np.minimum(weights, 4 * np.median(weights))
    flat = np.ones(len(x))

    def solve(w):
        adjusted = x * w[:, None]
        return np.linalg.solve(x.T @ adjusted + penalty, adjusted.T @ target)

    coefficients = solve(weights / np.mean(weights) if variant == "importance" else flat)
    if variant == "priority":
        priority = np.abs(x @ coefficients - y) + 0.1
        coefficients = solve(priority / np.mean(priority))
    return center, scale, coefficients


def predict(model, rows, variant):
    if variant == "analytic":
        frames = np.asarray([r["history"][1:] for r in rows])[:, :, -1]
        unsafe = (np.linalg.norm(frames[..., 3:5], axis=-1) > 0.15) | (
            np.linalg.norm(frames[..., :2], axis=-1) > 0.20
        )
        return unsafe.astype(float)
    x = feature_matrix([r["history"][1:] for r in rows], current=variant == "current")
    center, scale, w = model
    x = np.clip((x - center) / scale, -6, 6)
    design = np.concatenate((x, np.ones((*x.shape[:2], 1))), axis=-1)
    result = design @ w
    if variant == "marginal":
        result = np.clip(result, 0, 1)
        return result[..., 1] - result[..., 0]
    if variant == "joint":
        result = np.clip(result, 0, 1)
        total = np.maximum(result.sum(-1), 1e-12)
        return (result[..., 1] - result[..., 2]) / total
    if variant == "risk":
        return np.clip(result, 0, 1) - 0.33
    return np.clip(result, -1, 1)


def select(row, pred):
    index = 1
    for stage, expected in enumerate(pred, 1):
        if not row["eligible"][stage] or expected <= 0.02:
            break
        index += 1
    return index


def acquired_rows(batches):
    queried = sum(len(p.selected) for p in batches)
    eligible = sum(int(p.eligible.sum()) for p in batches)
    informative = sum(int(((p.release != p.continue_) & p.eligible).sum()) for p in batches)
    tails = sum(p.steps for p in batches)
    weights = np.concatenate([1 / p.probabilities for p in batches])
    weights = np.minimum(weights, 4 * np.median(weights))
    return {
        "scenarios": queried,
        "tail_steps": tails,
        "eligible_pairs": eligible,
        "discordant_pairs": informative,
        "conditional_weight_ess": float(weights.sum() ** 2 / (weights**2).sum()),
    }


def analyze(root):
    training = data(root / "train")
    panels = {s: data(root / s) for s in ("validation", "nominal", "ood")}
    all_keys = [{r["key"] for r in rows} for rows in [training, *panels.values()]]
    if sum(map(len, all_keys)) != len(set.union(*all_keys)):
        raise ValueError("Split leakage")
    initial = ReplayPool(training).prefix_steps
    metrics, episodes, estimates = [], [], {}
    strategy_specs = [(s, "delta", b) for s in STRATEGIES for b in BUDGETS]
    strategy_specs += [
        ("uniform", mode, 96) for mode in ("priority", "current", "joint", "marginal")
    ]
    strategy_specs += [("sensitivity", "importance", 96)]
    strategy_specs += [("uniform", mode, 96) for mode in ("risk", "analytic")]
    strategy_specs += [(s, "delta", "cap") for s in STRATEGIES]
    fit_root = root / "fits"
    fit_root.mkdir(exist_ok=True)
    for seed in SEEDS:
        selected = {s: acquire(ReplayPool(training), s, seed, max(BUDGETS)) for s in STRATEGIES}
        for strategy, variant, budget in strategy_specs:
            name = f"{strategy}.{variant}.{budget}"
            clock = time.monotonic()
            batches = (
                matched_cap(selected[strategy], TAIL_CAP)
                if budget == "cap"
                else selected[strategy][: budget // 8]
            )
            model = None if variant == "analytic" else train(batches, variant)
            acquisition = acquired_rows(batches)
            if model is not None:
                np.savez_compressed(
                    fit_root / f"{name}.{seed}.npz",
                    center=model[0],
                    scale=model[1],
                    weights=model[2],
                    keys=np.concatenate([p.selected for p in batches]),
                    draw_probabilities=np.concatenate([p.probabilities for p in batches]),
                )
            name_metrics = {"arm": name, "seed": seed, "prefix_steps": initial, **acquisition}
            name_metrics["total_steps"] = initial + acquisition["tail_steps"]
            for split, rows in panels.items():
                predicted = predict(model, rows, variant)
                residuals = []
                for row, difference in zip(rows, predicted):
                    y = np.array([r["success"] for r in row["outcomes"][1:]])
                    live = row["eligible"][1:]
                    residuals.extend(((difference - np.diff(y)) ** 2)[live])
                    index = select(row, difference)
                    fixed = row["outcomes"][DURATIONS.index(REFERENCE)]
                    score = row["outcomes"][index]
                    episodes.append(
                        dict(
                            arm=name,
                            seed=seed,
                            split=split,
                            key=row["key"],
                            controller=row["policy"],
                            stratum=(
                                "nominal"
                                if split == "nominal"
                                else STRATA[len(row["scenario"]["joints"])]
                            ),
                            duration=DURATIONS[index],
                            success=score["success"],
                            frozen=row["outcomes"][0]["success"],
                            fixed=fixed["success"],
                            oracle=int(y.max()),
                            fall=int(score["fall"] >= 0),
                            rmse=score["tracking_rmse"],
                            recovery_tick=score["recovery_tick"],
                            joules=score["energy"],
                            saturation_ticks=score["saturated_ticks"],
                            intervention_ticks=score["intervention_ticks"],
                        )
                    )
                name_metrics[f"{split}_mse"] = float(np.mean(residuals))
            name_metrics["wall_seconds"] = time.monotonic() - clock
            metrics.append(name_metrics)
    for name in sorted({row["arm"] for row in episodes}):
        estimates[name] = {}
        for split in panels:
            selected = [r for r in episodes if r["arm"] == name and r["split"] == split]
            manifest = {r["key"]: r["stratum"] for r in selected}
            effects = {}
            for base in ("frozen", "fixed"):
                effects[base] = paired_effect(
                    manifest,
                    POLICIES,
                    [
                        (r["key"], r["controller"], r["seed"], r["success"], r[base])
                        for r in selected
                    ],
                )
            estimates[name][split] = {
                **effects,
                "raw_success": float(np.mean([r["success"] for r in selected])),
                "regret": float(np.mean([r["oracle"] - r["success"] for r in selected])),
                "mean_ticks": float(np.mean([r["intervention_ticks"] for r in selected])),
            }
    table(root / "acquisition.csv", metrics)
    table(root / "episodes.csv", episodes)
    comparisons = {}
    validation = [r for r in episodes if r["split"] == "validation"]
    for budget in (*BUDGETS, "cap"):
        arm = [r for r in validation if r["arm"] == f"sensitivity.delta.{budget}"]
        uniform = {
            (r["key"], r["controller"], r["seed"]): r["success"]
            for r in validation
            if r["arm"] == f"uniform.delta.{budget}"
        }
        keys = {r["key"]: r["stratum"] for r in arm}
        contrast = [
            (
                r["key"],
                r["controller"],
                r["seed"],
                r["success"],
                uniform[r["key"], r["controller"], r["seed"]],
            )
            for r in arm
        ]
        comparisons[str(budget)] = paired_effect(keys, POLICIES, contrast)
    persist(
        root / "effects.json",
        {
            "reference": REFERENCE,
            "effects": estimates,
            "tail_cap": TAIL_CAP,
            "sensitivity_vs_uniform": comparisons,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    analyze(parser.parse_args().root)


if __name__ == "__main__":
    main()
