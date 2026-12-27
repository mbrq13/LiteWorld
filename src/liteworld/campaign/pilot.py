"""Gated fresh-data, three-fit comparison on one scheduled correction."""

import argparse
import fcntl
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import torch

from liteworld.campaign import authority, learning
from liteworld.campaign.physics import FIXED, SHAPED
from liteworld.campaign.screen import CONTROLLERS, table
from liteworld.campaign.statistics import SEEDS, nominal, paired_effect
from liteworld.campaign.watchdog import GPU_LOCK, persist, read
from liteworld.cc.deploy import Selector as LegacySelector
from liteworld.cc.sim import ACTIONS

CONTEXTS = (
    ("paired", "behavior", None),
    ("paired", "sensors", None),
    ("paired", "both", None),
    ("paired", "behavior", "response"),
    ("absolute", "behavior", None),
    ("risk", "behavior", None),
    ("utility", "behavior", None),
)
SPLITS = {
    "train": (104, 48, 0),
    "selection": (105, 32, 32),
    "margin": (106, 24, 32),
    "validation": (107, 32, 64),
}


def load_dataset(directory, bank):
    rows = [row for path in sorted(directory.glob("*.*.*.json")) for row in read(path)]
    histories = torch.tensor([r["history"] for r in rows], dtype=torch.float32)
    controller = torch.tensor([CONTROLLERS.index(r["controller"]) for r in rows])
    outcomes = []
    for row in rows:
        branches = {b["action"]: b for b in row["branches"]}
        if not row["early"] and set(branches) != set(bank):
            raise ValueError(f"Incomplete live branch bank for {row['key']}")
        outcomes.append([branches.get(name, branches["noop"]) for name in bank])
    success = torch.tensor([[b["success"] for b in o] for o in outcomes], dtype=torch.float32)
    utility = torch.tensor([[b["return"] for b in o] for o in outcomes], dtype=torch.float32)
    return rows, outcomes, (histories, controller, success, utility)


def model_path(directory, key, seed):
    return directory / f"{key}.{seed}.pt"


def fit_one(train, output, spec, seed, progress, done, total, device="cpu"):
    objective, context, auxiliary = spec
    key = "-".join(str(word) for word in spec if word is not None)
    path = model_path(output, key, seed)
    manifest = path.with_suffix(".json")
    lineage = {
        "model": key,
        "device": device,
        "seed": seed,
        "steps": 320,
        "learner_sha256": hashlib.sha256(Path(learning.__file__).read_bytes()).hexdigest(),
        "training_sha256": hashlib.sha256(b"".join(t.numpy().tobytes() for t in train)).hexdigest(),
    }
    if path.exists():
        raw = path.read_bytes()
        if read(manifest) != {**lineage, "weights_sha256": hashlib.sha256(raw).hexdigest()}:
            raise ValueError(f"Checkpoint lineage or contents changed: {path}")
        model = learning.Selector(train[-1].shape[1], context, objective)
        model.load_state_dict(torch.load(io.BytesIO(raw), weights_only=True))
        return model.eval()
    model = learning.fit(
        *train,
        context=context,
        objective=objective,
        seed=seed,
        steps=320,
        auxiliary=auxiliary,
        device=device,
    )
    temp = path.with_suffix(".tmp")
    torch.save(model.state_dict(), temp)
    persist(manifest, {**lineage, "weights_sha256": hashlib.sha256(temp.read_bytes()).hexdigest()})
    temp.replace(path)
    persist(progress, {"count": done, "total": total})
    return model


@torch.inference_mode()
def inferred(model, panel):
    histories, controllers = panel[:2]
    return model(histories, controllers).numpy()


def legacy_choice(rows, bank, seed):
    legacy = LegacySelector(seed)
    return np.array(
        [
            0 if row["early"] else bank.index(ACTIONS[legacy(row["history"], row["controller"])])
            for row in rows
        ]
    )


def choose(scores, rows, threshold):
    return np.where(
        (scores.max(axis=1) > threshold) & ~np.array([r["early"] for r in rows], dtype=bool),
        scores.argmax(axis=1),
        0,
    )


def random_match(margin_choices, margin_rows, rows, seed):
    """Draw from controller-specific marginal frequencies estimated on margin keys."""
    rng = np.random.default_rng(seed)
    draws = np.zeros(len(rows), dtype=int)
    for controller in CONTROLLERS:
        population = margin_choices[
            [
                row["controller"] == controller and not row["early"] and row["family"] != "sham"
                for row in margin_rows
            ]
        ]
        index = [
            i for i, row in enumerate(rows) if row["controller"] == controller and not row["early"]
        ]
        if population.size:
            draws[index] = rng.choice(population, size=len(index))
    return draws


def selected(choices, rows, outcomes):
    return [
        {
            "key": row["key"],
            "controller": row["controller"],
            "family": row["family"],
            "action": int(action),
            "success": branch[int(action)]["success"],
            "error": branch[int(action)]["error"],
            "utility": branch[int(action)]["return"],
            "energy": branch[int(action)]["energy"],
            "progress_m": branch[int(action)]["progress_m"],
        }
        for action, row, branch in zip(choices, rows, outcomes)
    ]


def effects(records, comparator, metric="success"):
    comparison = {s: {(d["key"], d["controller"]): d for d in comparator[s]} for s in SEEDS}
    return paired_effect(
        {d["key"]: d["family"] for d in records[SEEDS[0]]},
        CONTROLLERS,
        [
            (
                d["key"],
                d["controller"],
                s,
                d[metric],
                comparison[s][d["key"], d["controller"]][metric],
            )
            for s in SEEDS
            for d in records[s]
        ],
    )


def nominal_effect(records, comparator):
    comparison = {s: {(d["key"], d["controller"]): d for d in comparator[s]} for s in SEEDS}
    return nominal(
        {d["key"]: d["family"] for d in records[SEEDS[0]]},
        CONTROLLERS,
        [
            (d["key"], d["controller"], s, d["success"], row["success"], d["error"], row["error"])
            for s in SEEDS
            for d in records[s]
            for row in [comparison[s][d["key"], d["controller"]]]
        ],
    )


def threshold(panel, scores, saturation):
    allowed = np.array([not r["early"] and r["family"] != "sham" for r in panel], dtype=bool)
    sham = np.array([r["family"] == "sham" for r in panel], dtype=bool)
    cutoff = float(np.quantile(scores[allowed].max(axis=1), 1 - saturation, method="higher"))
    return max(cutoff, 0.0, float(scores[sham].max()))


def split_records(records, sham=False):
    return {s: [r for r in records[s] if (r["family"] == "sham") == sham] for s in SEEDS}


def latency(model, tensors):
    timings = []
    for _ in range(64):
        start = time.perf_counter_ns()
        inferred(model, (tensors[0][:1], tensors[1][:1]))
        timings.append((time.perf_counter_ns() - start) / 1e6)
    return float(np.median(timings[8:]))


def pilots(output, bank, device="cpu"):
    for split in SPLITS:
        authority.verified_panel(output / f"{split}.json", output / split)
    data = {split: load_dataset(output / split, bank) for split in SPLITS}
    rows, outcomes, training = data["train"]
    allowed = [not row["early"] for row in rows]
    train = tuple(t[allowed] for t in training)
    constant = int(
        np.mean([[(b["success"], b["return"]) for b in row] for row in outcomes], axis=0)[
            :, 0
        ].argmax()
    )
    records = {}
    margins = {}
    times = {}
    coverages = (0.10, 0.30, 0.60)
    splits = ("selection", "validation")
    for split in splits:
        rows, outcomes, _ = data[split]
        controls = {
            "frozen": np.zeros(len(rows), dtype=int),
            "constant": np.where([r["early"] for r in rows], 0, constant),
        }
        records[split] = {
            k: {s: selected(v, rows, outcomes) for s in SEEDS} for k, v in controls.items()
        }
        records[split]["liteworld"] = {
            seed: selected(legacy_choice(rows, bank, seed), rows, outcomes) for seed in SEEDS
        }
    for index, spec in enumerate(CONTEXTS):
        for n, seed in enumerate(SEEDS, start=1):
            model = fit_one(
                train,
                output,
                spec,
                seed,
                output / "fit_progress.json",
                index * len(SEEDS) + n,
                len(CONTEXTS) * len(SEEDS),
                device,
            )
            key = "-".join(str(word) for word in spec if word is not None)
            row_data, _, tensor_data = data["margin"]
            margin_scores = inferred(model, tensor_data)
            times[f"{key}-{seed}"] = latency(model, tensor_data)
            for coverage in coverages:
                label = f"{key}-{coverage:g}"
                cutoff = threshold(row_data, margin_scores, coverage)
                margins[f"{label}-{seed}"] = cutoff
                margin_choices = choose(margin_scores, row_data, cutoff)
                for split in splits:
                    rows, outcomes, tensor_data = data[split]
                    scores = inferred(model, tensor_data)
                    records[split].setdefault(label, {})[seed] = selected(
                        choose(scores, rows, cutoff), rows, outcomes
                    )
                    if spec == ("paired", "behavior", None):
                        records[split].setdefault(f"frequency-{coverage:g}", {})[seed] = selected(
                            random_match(margin_choices, row_data, rows, seed), rows, outcomes
                        )
    persist(
        output / "fit_progress.json",
        {"count": len(CONTEXTS) * len(SEEDS), "total": len(CONTEXTS) * len(SEEDS)},
    )
    estimates = {}
    for split in splits:
        arms = records[split]
        baseline = split_records(arms["frozen"])
        sham_baseline = split_records(arms["frozen"], sham=True)
        estimates[split] = {
            label: {
                "success": effects(split_records(arm), baseline),
                "utility": effects(split_records(arm), baseline, metric="utility"),
                "nominal": nominal_effect(split_records(arm, sham=True), sham_baseline),
                "coverage": float(
                    np.mean([r["action"] != 0 for s in SEEDS for r in split_records(arm)[s]])
                ),
            }
            for label, arm in arms.items()
        }
        table(
            output / f"{split}_decisions.csv",
            [
                {"arm": label, "seed": seed, **r}
                for label, arm in arms.items()
                for seed in SEEDS
                for r in arm[seed]
            ],
        )
    selection = estimates["selection"]

    def eligible(summary):
        return summary["nominal"]["harms"] == 0 and summary["nominal"]["error"]["upper95"] <= 0.03

    candidates = [
        label
        for label, summary in selection.items()
        if label.startswith("paired-") and eligible(summary)
    ]
    comparators = [
        label
        for label, summary in selection.items()
        if not label.startswith("paired-") and eligible(summary)
    ]

    def rank(label):
        return (
            selection[label]["success"]["pooled"]["mean"],
            selection[label]["utility"]["pooled"]["mean"],
            -selection[label]["coverage"],
        )

    winner = max(candidates, key=rank, default=None)
    comparator = max(comparators, key=rank)
    verdict = {"candidate": winner, "comparator": comparator, "passed": False}
    if winner:
        d = estimates["validation"][winner]
        comparison = effects(
            split_records(records["validation"][winner]),
            split_records(records["validation"][comparator]),
        )
        verdict["comparison"] = comparison
        verdict["passed"] = bool(
            eligible(d)
            and d["success"]["pooled"]["mean"] >= 0.05
            and d["success"]["pooled"]["lo"] > 0
            and all(effect["lo"] > 0 for effect in d["success"]["by_controller"].values())
            and min(d["success"]["pooled"]["by_seed"].values()) >= 0
            and comparison["pooled"]["lo"] > 0
        )
    persist(
        output / "pilot.json",
        {
            "effects": estimates,
            "margins": margins,
            "cpu_latency_median_ms": times,
            "constant": bank[constant],
            "validation_gate": verdict,
        },
    )


def run(args):
    gate = read(args.authority / "gates.json")
    if not read(args.authority / "verified.json"):
        raise RuntimeError("A complete, verified authority panel is required")
    if not gate or not gate["qualified_libraries"]:
        raise RuntimeError("No library passed independent authority gates")
    raw = args.design.read_bytes()
    template = json.loads(raw)
    verified_rows = authority.verified_panel(args.design, args.authority)
    if authority.summarize(verified_rows, template)[1] != gate:
        raise RuntimeError("Recorded qualification does not match the verified authority outcomes")
    selected = gate["qualified_libraries"][0]
    bank = {"fixed": FIXED, "shaped": FIXED + SHAPED, "duration": tuple(template["actions"])}[
        selected
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    design_record = {"sha256": hashlib.sha256(raw).hexdigest(), "bank": bank, "splits": SPLITS}
    normalized = json.loads(json.dumps(design_record))
    if read(args.output / "pilot_design.json", normalized) != normalized:
        raise ValueError("Pilot parameters changed")
    persist(args.output / "pilot_design.json", design_record)
    if args.phase == "fit":
        torch.set_num_threads(1)
        if torch.cuda.is_available():
            GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)
            with GPU_LOCK.open("a") as claim:
                fcntl.flock(claim, fcntl.LOCK_EX)
                pilots(args.output, bank, "cuda")
        else:
            pilots(args.output, bank)
        return
    split, count, sham = SPLITS[args.phase]
    template.update(
        split=split,
        preflight_split=split,
        keys_per_family=count,
        preflight_keys=sham,
        actions=bank,
        sham_branches=True,
    )
    descriptor = args.output / f"{args.phase}.json"
    persist(descriptor, template)
    authority.run(descriptor, args.output / args.phase, args.workers, summarize_gate=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", type=Path)
    parser.add_argument("authority", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("phase", choices=[*SPLITS, "fit"])
    parser.add_argument("--workers", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
