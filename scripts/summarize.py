"""Create pooled timing and compute tables from the saved experiment logs."""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path("results")


def read(name):
    return json.loads((ROOT / name).read_text())


def write(name, rows):
    with (ROOT / name).open("w") as fp:
        out = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def summarize():
    stages = []
    for stage in ("pilot", "full"):
        d = read(f"{stage}_audit.json")
        stages.append(
            dict(
                stage=stage + "_generation",
                wall_s=d["wall_s"],
                cpu_s=d["cpu_s"],
                peak_process_rss_mib=d["peak_worker_mib"],
                gpu_allocated_mib=None,
            )
        )
        for model in (
            ["plain", "ctx0", "single"]
            if stage == "pilot"
            else ["plain", "ctx0", "single", "ctx1", "ctx2"]
        ):
            d = read(f"{stage}_{model}.json")
            stages.append(
                dict(
                    stage=stage + "_" + model,
                    wall_s=d["wall_s"],
                    cpu_s=d["cpu_s"],
                    peak_process_rss_mib=d["rss_mib"],
                    gpu_allocated_mib=d["gpu_allocated_mib"],
                )
            )
    for label in ["difficulty", "calibration", "validation", "fast", "final"]:
        d = read(label + "_time.json")
        stages.append(
            dict(
                stage=label + "_control",
                wall_s=d["wall_s"],
                cpu_s=d["cpu_s"],
                peak_process_rss_mib=d["peak_worker_mib"],
                gpu_allocated_mib=None,
            )
        )
    write("compute.csv", stages)
    print(
        "Recorded stage time (wall / CPU seconds)",
        sum(s["wall_s"] for s in stages),
        sum(s["cpu_s"] for s in stages),
    )
    spec = read("final_protocol.json")
    pooled = []
    for method in spec["methods"]:
        times = []
        for case in spec["cases"]:
            for seed in spec["seeds"]:
                path = Path(f"runs/final/episodes/{case}_{seed}_{method}.json")
                times.extend(json.loads(path.read_text())["plan_ms"])
        if times:
            pooled.append(
                dict(
                    method=method,
                    plans=len(times),
                    p50_ms=np.median(times),
                    p95_ms=np.percentile(times, 95),
                    over_100ms=int((np.array(times) > 100).sum()),
                )
            )
    write("planning.csv", pooled)


if __name__ == "__main__":
    summarize()
