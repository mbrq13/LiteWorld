"""Compare residual and paired policies on identical validation scenarios."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from liteworld.campaign.statistics import SEEDS, paired_effect
from liteworld.campaign.watchdog import read


def load(path):
    table = {}
    with path.open(newline="") as reader:
        for row in csv.DictReader(reader):
            identity = row["arm"], int(row["key"]), row["controller"], int(row["seed"])
            if identity in table:
                raise ValueError(f"Duplicate decision: {identity}")
            table[identity] = row
    return table


def run(root):
    early = root / "early-force"
    residual = load(root / "residual-early-force" / "decisions.csv")
    paired = load(early / "decisions.csv")
    panel = [r for path in sorted((early / "116").glob("*.*.*.json")) for r in read(path)]
    if len(panel) != 160 or len({(r["key"], r["controller"]) for r in panel}) != 160:
        raise ValueError("Unexpected early-force validation panel")
    deltas = []
    for row in panel:
        history = np.asarray(row["history"], dtype=np.float32)
        digest = hashlib.sha256(history.tobytes()).hexdigest()
        for seed in SEEDS:
            index = row["key"], row["controller"], seed
            base = residual[("frozen", *index)]
            ref = paired[("frozen", *index)]
            if base["history_sha256"] != digest:
                raise ValueError(f"Observation mismatch at {index}")
            if any(
                float(base[k]) != float(ref[k])
                for k in ("success", "error", "energy", "progress_m")
            ):
                raise ValueError(f"Frozen rollout mismatch at {index}")
            if row["family"] != "sham":
                paired_trial = paired[("paired", *index)]
                residual_trial = residual[("residual", *index)]
                deltas.append(
                    (*index, int(residual_trial["success"]), int(paired_trial["success"]))
                )
    manifest = {r["key"]: r["family"] for r in panel if r["family"] != "sham"}
    return paired_effect(manifest, ("cts", "moe"), deltas)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.runs), indent=2))


if __name__ == "__main__":
    main()
