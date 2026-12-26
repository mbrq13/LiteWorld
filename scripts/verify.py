"""Independently verify exported metrics, test assignments and model identities."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def verify():
    root = Path("results")
    spec = json.loads((root / "final_protocol.json").read_text())
    rows = list(csv.DictReader((root / "final_episodes.csv").open()))
    assert len(rows) == len(spec["methods"]) * len(spec["cases"]) * len(spec["seeds"])
    keyed = {(r["method"], r["scenario"], int(r["seed"])): r for r in rows}
    assert len(keyed) == len(rows)
    for name, digest in spec["weights"].items():
        assert hashlib.sha256(Path(f"runs/full/{name}.pt").read_bytes()).hexdigest() == digest
    for case in spec["cases"]:
        for seed in spec["seeds"]:
            group = [keyed[m, case, seed] for m in spec["methods"]]
            assert len({r["task"] for r in group}) == 1
            for r in group:
                assert int(r["complete"]) + int(r["fall"]) == 1
                vx, vy, yaw = (float(r[key]) for key in ("vx", "vy", "yaw"))
                np.testing.assert_allclose(float(r["score"]), np.sqrt(vx**2 + vy**2 + 0.4 * yaw**2))
    for summary in csv.DictReader((root / "final_summary.csv").open()):
        group = [keyed[summary["method"], summary["scenario"], i] for i in spec["seeds"]]
        for k in ("score", "vx", "vy", "yaw", "fall", "complete", "forward_m", "distance_m"):
            np.testing.assert_allclose(
                float(summary[k + "_mean"]), np.mean([float(r[k]) for r in group])
            )
    for pair in csv.DictReader((root / "final_paired.csv").open()):
        left, right = pair["contrast"].split("-")
        k = pair["metric"]
        diff = [
            float(keyed[left, pair["scenario"], i][k]) - float(keyed[right, pair["scenario"], i][k])
            for i in spec["seeds"]
        ]
        np.testing.assert_allclose(float(pair["mean"]), np.mean(diff))
        assert len(diff) == int(pair["n"])
    print(
        f"Verified {len(rows)} episodes, {len(spec['weights'])} model files and all paired means."
    )


if __name__ == "__main__":
    verify()
