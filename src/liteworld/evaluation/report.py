"""Episode-level aggregation and paired bootstrap, with explicit denominators."""

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from liteworld.data.windows import tensors
from liteworld.evaluation.closed import METHODS
from liteworld.models.world import restore


def csv_write(path, rows):
    with Path(path).open("w") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def interval(values):
    x = np.array(values, dtype=float)
    if not len(x):
        return dict(n=0, mean=None, sd=None, lo=None, hi=None)
    rng = np.random.default_rng(9401)
    sample = rng.choice(x, (10000, len(x))).mean(1)
    lo, hi = np.percentile(sample, [2.5, 97.5])
    return dict(n=len(x), mean=x.mean(), sd=x.std(ddof=1) if len(x) > 1 else None, lo=lo, hi=hi)


def aggregate(label):
    protocol = json.loads(Path(f"results/{label}_protocol.json").read_text())
    rows, summary, paired = [], [], []
    for case in protocol["cases"]:
        grouped = {}
        for method in protocol["methods"]:
            group = []
            lat = []
            for seed in protocol["seeds"]:
                d = json.loads(
                    Path(f"runs/{label}/episodes/{case}_{seed}_{method}.json").read_text()
                )
                assert (case, method, seed) == (d["scenario"], d["method"], d["seed"])
                lat.extend(d["plan_ms"])
                row = {k: v for k, v in d.items() if not isinstance(v, list)}
                row["intervention_rms"] = np.sqrt(
                    np.mean((np.array(d["commands"]) - np.array(d["reference"])[: d["steps"]]) ** 2)
                )
                row["target_m"] = np.array(d["reference"])[:, 0].sum() * 0.1
                group.append(row)
                rows.append(row)
            grouped[method] = group
            s = dict(
                scenario=case,
                method=method,
                n=len(group),
                plans=len(lat),
                p50_ms=np.median(lat) if lat else None,
                p95_ms=np.percentile(lat, 95) if lat else None,
            )
            for key in (
                "score",
                "vx",
                "vy",
                "yaw",
                "complete",
                "fall",
                "forward_m",
                "distance_m",
                "recovery_s",
                "recovered",
                "recovery_capped_s",
                "intervention_rms",
                "target_m",
            ):
                v = interval([r[key] for r in group if r[key] is not None])
                s.update({key + "_" + k: x for k, x in v.items()})
            summary.append(s)
        for left, right in [
            ("B3", "B2"),
            ("B3", "B0"),
            ("B3", "B1"),
            ("B4", "B3"),
            ("B3", "Single"),
        ]:
            if left not in grouped or right not in grouped:
                continue
            pairs = list(zip(grouped[left], grouped[right]))
            assert all(a["task"] == b["task"] and a["seed"] == b["seed"] for a, b in pairs)
            for k in ("score", "vx", "vy", "yaw", "forward_m", "fall", "recovery_capped_s"):
                diffs = [a[k] - b[k] for a, b in pairs if a[k] is not None and b[k] is not None]
                if diffs:
                    paired.append(
                        dict(
                            scenario=case, contrast=left + "-" + right, metric=k, **interval(diffs)
                        )
                    )
    for key, data in [("episodes", rows), ("summary", summary), ("paired", paired)]:
        csv_write(f"results/{label}_{key}.csv", data)
    return summary


@torch.inference_mode()
def predictive(cfg):
    torch.set_num_threads(1)
    s, h, u, y = tensors("full", "test", cfg, "cpu")
    rows, latency = [], []
    for stage, method in [("pilot", "B3")] + [("full", m) for m in ("B2", "B3", "B4", "Single")]:
        models = [restore(f"runs/{stage}/{m}.pt") for m in METHODS[method]]
        predictions = torch.stack([m(s, h, u) for m in models])
        rmse = (predictions.mean(0) - y).square().mean(0).sqrt().numpy()
        for i, values in enumerate(rmse):
            rows.append(
                dict(
                    stage=stage,
                    method=method,
                    horizon_s=(i + 1) / 10,
                    windows=len(s),
                    **dict(zip("vx vy yaw gx gy wx wy clearance vz".split(), values)),
                )
            )
        for steps in (1, cfg["horizon"]):
            times = []
            for i in range(525):
                start = time.perf_counter()
                torch.stack(
                    [m(s[i : i + 1], h[i : i + 1], u[i : i + 1, :steps]) for m in models]
                ).mean(0)
                times.append(1000 * (time.perf_counter() - start))
            latency.append(
                dict(
                    stage=stage,
                    method=method,
                    steps=steps,
                    params=sum(p.numel() for m in models for p in m.parameters()),
                    p50_ms=np.median(times[25:]),
                    p95_ms=np.percentile(times[25:], 95),
                )
            )
    csv_write("results/prediction.csv", rows)
    csv_write("results/inference.csv", latency)
