"""Cross-check released V2 results from immutable model identities and episode records."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from liteworld.v2.course import END, GOAL
from liteworld.v2.data import OUT, RUN


def read(name):
    return list(csv.DictReader((OUT / name).open()))


def verify():
    protocol = json.loads((OUT / "final_protocol.json").read_text())
    for name, sha in protocol["hashes"].items():
        p = (RUN if name.endswith(".pt") else OUT) / name
        assert hashlib.sha256(p.read_bytes()).hexdigest() == sha
    historical = json.loads(Path("results/final_protocol.json").read_text())
    for name, sha in historical["weights"].items():
        assert hashlib.sha256(Path(f"runs/full/{name}.pt").read_bytes()).hexdigest() == sha
    rows = read("final_episodes.csv")
    index = {(d["kind"], d["method"], int(d["seed"])): d for d in rows}
    assert (
        len(index)
        == len(rows)
        == len(protocol["cases"]) * len(protocol["methods"]) * len(protocol["seeds"])
    )
    for kind in protocol["cases"]:
        for seed in protocol["seeds"]:
            group = [index[kind, m, seed] for m in protocol["methods"]]
            assert len({x["pair"] for x in group}) == 1
            for row in group:
                assert 0 < float(row["time_capped"]) <= END * 0.1
                ok = int(row["success"])
                if int(row["fall"]) or int(row["collision"]):
                    assert not ok and float(row["effective_m"]) == 0
                assert float(row["effective_m"]) <= GOAL
                score = sum(
                    float(row[k]) ** 2 * w for k, w in zip(["vx", "vy", "yaw"], [1, 1, 0.4])
                )
                np.testing.assert_allclose(score, float(row["tracking"]) ** 2)
    for row in read("final_summary.csv") + read("final_pooled.csv"):
        cases = protocol["cases"] if row["kind"] == "pooled" else [row["kind"]]
        sub = [index[c, row["method"], s] for c in cases for s in protocol["seeds"]]
        assert len(sub) == int(row["n"])
        for k in [
            "success",
            "fall",
            "collision",
            "x_m",
            "effective_m",
            "tracking",
            "adapt_s",
            "unstable",
        ]:
            np.testing.assert_allclose(np.mean([float(r[k]) for r in sub]), float(row[k]))
    for row in read("final_paired.csv"):
        left, right = row["contrast"].split(" minus ")
        cases = protocol["cases"] if row["kind"] == "pooled" else [row["kind"]]

        def vals(m):
            return np.asarray(
                [[float(index[c, m, s][row["metric"]]) for s in protocol["seeds"]] for c in cases]
            )

        d = (vals(left) - vals(right)).mean(0)
        boots = np.random.default_rng(711).choice(d, (10000, len(d))).mean(1)
        np.testing.assert_allclose(
            [d.mean(), *np.percentile(boots, [2.5, 97.5])],
            [float(row[k]) for k in ("mean", "lo", "hi")],
            atol=1.0e-10,
        )
    print(
        "All scores, pair identities, primary means, bootstrap intervals and V1/V2 control weights verified.",
        len(rows),
    )
