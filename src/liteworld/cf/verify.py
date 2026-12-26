"""Audit frozen weights, cluster resampling and event-level consistency offline."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from liteworld.cf.stats import OUT, interval, read
from liteworld.cf.train import SEEDS
from liteworld.cf.trials import jobs


def verify():
    for manifest in ("protocol", "weights"):
        for line in (OUT / f"{manifest}.sha256").read_text().splitlines():
            sha, name = line.split()
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == sha, name
    mode = json.loads((OUT / "selection.json").read_text())["selected"]
    for label in ("internal", "transfer"):
        buckets = defaultdict(list)
        pairs = defaultdict(set)
        for stage in ["transfer"] if label == "transfer" else ["baselines", "learned"]:
            rows = read(stage + "_episodes")
            assert len(rows) == len(jobs(stage, mode))
            for job, r in zip(jobs(stage, mode), rows):
                assert job == (
                    r["robot"],
                    r["kind"],
                    int(r["seed"]),
                    r["method"],
                    int(r["fit"]),
                    r["mode"],
                )
                if int(r["fall"]) or int(r["collision"]):
                    assert (
                        not int(r["success"])
                        and float(r["effective_m"]) == 0
                        and float(r["time_capped"]) == 6
                    )
                pairs[r["seed"], r["kind"]].add(r["pair"])
                for c in ("all", r["kind"]):
                    buckets[c, r["method"], r["seed"]].append(r)
        assert all(len(p) == 1 for p in pairs.values())

        def vector(c, m, k):
            return np.array(
                [
                    np.mean([float(r[k]) for r in buckets[c, m, s]])
                    for s in sorted({s for s, _ in pairs})
                ]
            )

        for row in read(label + "_summary"):
            for key in [
                "success",
                "fall",
                "collision",
                "effective_m",
                "tracking",
                "time_capped",
                "watts",
            ]:
                np.testing.assert_allclose(
                    vector(row["kind"], row["method"], key).mean(), float(row[key])
                )
        for row in read(label + "_paired"):

            def vals(m):
                return vector(row["kind"], m, row["metric"])

            diff = interval(vals(row["left"]) - vals(row["right"]))
            for key, value in diff.items():
                np.testing.assert_allclose(value, float(row[key]), atol=1e-9)
    for split, n in [("test", 640), ("val", 512)]:
        branches = read(split + "_branches")
        assert len(branches) == n * 6
        for i in range(0, len(branches), 6):
            group = branches[i : i + 6]
            assert len({(r["seed"], r["tick"]) for r in group}) == 1
            assert sum(int(r["oracle"]) for r in group) == 1
            assert [int(r["option"]) for r in group] == list(range(6))
    secondary()
    assert len(read("inside_episodes")) == 440
    assert len(read("gauge_runs")) == 72
    for seed in SEEDS:
        assert len([r for r in read("test_choice") if int(r["seed"]) == seed]) == 12
    print(
        "Verified control weights, task pairs, primary and transfer intervals, branch groups and table sizes."
    )


def secondary():
    """Reconstruct exploratory controls from source-level records."""
    for tag, n, left in [("inside", 440, "cem_direct"), ("cost", 720, "costCF")]:
        episodes = read(("cost_control" if tag == "cost" else tag) + "_episodes")
        assert len(episodes) == n
        pairs = defaultdict(set)
        values = defaultdict(list)
        for r in episodes:
            pairs[r["kind"], r["seed"]].add(r["pair"])
            for kind in (r["kind"], "all"):
                values[kind, r["seed"], r["method"]].append(r)
        assert all(len(p) == 1 for p in pairs.values())
        seeds = sorted(set(seed for _, seed in pairs))
        assert len(seeds) == 20
        for row in read(tag + "_paired"):

            def means(m):
                return np.array(
                    [
                        np.mean(
                            [float(x[row["metric"]]) for x in values[row.get("kind", "all"), s, m]]
                        )
                        for s in seeds
                    ]
                )

            diff = interval(means(left) - means(row.get("other", "costObs")))
            for k, v in diff.items():
                np.testing.assert_allclose(v, float(row[k]), atol=1e-9)
    for row in read("gauge_runs"):
        name = "_".join(row[k] for k in ("robot", "method", "kind", "level", "seed"))
        record = json.loads((OUT / "gauge" / (name + ".json")).read_text())
        for k, v in record["official"]["target_pos_velocity"].items():
            np.testing.assert_allclose(float(row[k]), v["mean"])
    manifest = read("manifest")
    assert len(manifest) == len({x["seed"] for x in manifest}) == 769
    for rec in manifest:
        path = Path("datasets/cf") / rec["split"] / (rec["seed"] + ".npz")
        if path.exists():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == rec["sha256"]
