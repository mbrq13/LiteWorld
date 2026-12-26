"""Checkpoint RoboGauge's documented Stress benchmark without replacing its metrics.

Run through scripts/cc_gauge.py to isolate the pinned simulator from LiteWorld.
Each shard runs the native StressPipeline. Its YAML retains the MultiPipeline
outputs consumed by StressPipeline.aggregate_results, including rounded fields.
"""

import hashlib
import itertools
import json
import math
import os
import re
import time
import uuid
from pathlib import Path

REVISION = "add2c7ee0185ea8fd93d242f86e1c8cac6e9913b"
TREE = "d4342ec49886224ccea796b8226fe929d8a1e336a4f6c9230605647587baf126"
MODELS = {
    "cts100": ("go2", "go2_cts_max2_100k.pt"),
    "moe137": ("go2_moe", "go2_moe_cts_137k_0.6739.pt"),
}
TERRAINS = ("flat", "slope_fd", "slope_bd", "stairs_fd", "stairs_bd", "wave", "obstacle")
FRICTIONS = tuple(i / 10 for i in range(2, 11))
FULL = tuple(itertools.product(TERRAINS, FRICTIONS))
PROFILE = (("flat", 0.6), ("wave", 0.6))
METRICS = (
    "lin_vel_err",
    "ang_vel_err",
    "dof_limits",
    "dof_power",
    "orientation_stability",
    "torque_smoothness",
    "friction_margin",
    "zmp_margin",
)


def check_tree(root: Path):
    """Hash every byte of upstream code and assets, excluding runtime caches and logs."""
    digest = hashlib.sha256()
    for directory in ("resources", "robogauge"):
        for path in sorted((root / directory).rglob("*"), key=str):
            if path.is_file() and "__pycache__" not in path.parts:
                checksum = hashlib.sha256(path.read_bytes()).hexdigest()
                digest.update(f"{checksum}  {path.relative_to(root)}\n".encode())
    if digest.hexdigest() != TREE:
        raise ValueError(f"Expected unmodified wty-yy/RoboGauge@{REVISION}")


def arguments(policy, experiment, terrains=TERRAINS, frictions=FRICTIONS):
    """CMD.md Stress Pipeline, one worker and uncompressed native logs."""
    return [
        "--task-name",
        MODELS[policy][0],
        "--experiment-name",
        experiment,
        "--stress-benchmark",
        "--stress-terrain-names",
        *terrains,
        "--num-processes",
        "1",
        "--seeds",
        "0",
        "1",
        "2",
        "--search-seeds",
        "0",
        "1",
        "2",
        "3",
        "4",
        "--frictions",
        *map(str, frictions),
        "--headless",
    ]


def read_cells(summary, policy, expected=None):
    model = "{ROBOGAUGE_ROOT_DIR}/resources/models/go2/" + MODELS[policy][1]
    if not summary or summary["model_path"] != model:
        raise ValueError(f"Missing Stress output or wrong {policy} model")
    return unpack_cells(summary, expected)


def unpack_cells(summary, expected=None):
    """Invert only the outer YAML packaging of native StressPipeline results.

    Upstream catches worker exceptions and can still write partial output. Require
    exact unique coverage and complete MultiPipeline summaries. A zero-level
    search contributes a real null row. Never turn a missing evaluation into one.
    """
    rows = {}
    for key, result in summary.items():
        if key in {"model_path", "summary", "robust_score", "benchmark_score", "scores"}:
            continue
        match = re.fullmatch(r"(.+)_(None|[0-9]+)_baseMass0_friction([0-9.]+)", key)
        if not match:
            raise ValueError(f"Unexpected Stress key {key}")
        terrain, raw_level, friction = match.groups()
        cell = terrain, float(friction)
        level = None if raw_level == "None" else int(raw_level)
        if cell in rows or cell not in FULL:
            raise ValueError(f"Duplicate or unexpected cell {key}")
        if (terrain == "flat") != (level is None) or (level is not None and level > 10):
            raise ValueError(f"Invalid level {key}")
        if level == 0:
            if result is not None:
                raise ValueError(f"Unexpected evaluation for failed search {key}")
        else:
            seeds = {f"Seed_{seed}_BaseMass_0_Friction_{friction}" for seed in range(3)}
            if (
                result is None
                or result["terrain_name"] != terrain
                or result["terrain_level"] != (level or 0)
                or set(result["success"]) != seeds
                or set(result["terrain_weighted_summary"]) != set(METRICS)
            ):
                raise ValueError(f"Incomplete evaluation {key}")
            fields = [result["summary"]["terrain_quality_score"]]
            fields.extend(result["terrain_weighted_summary"].values())
            for field in fields:
                for quantile in ("mean", "mean@25", "mean@50"):
                    if not math.isfinite(float(field[quantile].split(" ± ")[0])):
                        raise ValueError(f"Nonfinite metric {key}")
        rows[cell] = {
            "data": {"terrain_name": terrain, "friction": float(friction), "base_mass": 0},
            "results": result,
            "level": level,
            "success": level != 0,
        }
    if expected is not None and set(rows) != set(expected):
        raise ValueError(f"Unexpected Stress coverage {set(expected) ^ set(rows)}")
    return rows


def pipeline_for(argv):
    from robogauge.tasks.pipeline import StressPipeline
    from robogauge.utils.helpers import parse_args

    args = parse_args(argv)
    args.run_name = "run_" + uuid.uuid4().hex[:12]  # keep interrupted attempts
    return StressPipeline(args)


def aggregate(policy, experiment, shards, *, profile=False):
    """Apply the upstream Stress aggregator once over all raw Multi results."""
    expected = PROFILE if profile else FULL
    rows = {}
    for summary in shards:
        cells = read_cells(summary, policy)
        if rows.keys() & cells.keys():
            raise ValueError("Duplicate Stress cells")
        rows.update(cells)
    if set(rows) != set(expected):
        raise ValueError(f"Expected {len(expected)} unique Stress cells, got {len(rows)}")
    argv = (
        arguments(policy, experiment, ("flat", "wave"), (0.6,))
        if profile
        else arguments(policy, experiment)
    )
    pipeline = pipeline_for(argv)
    pipeline.add_static_info("model_path", shards[0]["model_path"])
    output = pipeline.aggregate_results(list(rows.values()))
    read_cells(output, policy, expected)
    return output


def _write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    tmp.replace(path)


def run(out: Path, policy, experiment, *, profile=False, limit=None, reuse=None):
    """One process per policy. Publish a full score only after all 63 cells pass validation."""
    import mujoco
    import torch
    import yaml

    if mujoco.__version__ != "3.2.3" or torch.__version__.split("+")[0] != "2.5.1":
        raise RuntimeError("Expected RoboGauge MuJoCo 3.2.3 and LiteWorld PyTorch 2.5.1")
    spec = {
        "upstream": REVISION,
        "tree_sha256": TREE,
        "policy": policy,
        "experiment": experiment,
        "mujoco": mujoco.__version__,
        "torch": torch.__version__,
        "scope": "profile_only" if profile else "full",
        "reuse_profile_sha256": hashlib.sha256(reuse.read_bytes()).hexdigest() if reuse else None,
    }
    manifest = out / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != spec:
            raise ValueError("Resume settings changed. Choose a new experiment name.")
    else:
        _write(manifest, spec)
    shards = []
    if reuse:
        summary = yaml.safe_load(reuse.read_text())
        read_cells(summary, policy, PROFILE)
        shards.append(summary)
    todo = [c for c in FULL if not reuse or c not in PROFILE]
    groups = [PROFILE] if profile else [(cell,) for cell in todo]
    new = 0
    for index, group in enumerate(groups):
        terrain, friction = group[0]
        key = "profile" if profile else f"{terrain}_{friction}"
        checkpoint = out / f"{key}.json"
        argv = arguments(policy, f"{experiment}_{key}", tuple(t for t, _ in group), (friction,))
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text())
            if saved["argv"] != argv:
                raise ValueError(f"Checkpoint arguments differ for {key}")
            summary = saved["result"]
        else:
            if limit is not None and new >= limit:
                done = index + (len(PROFILE) if reuse else 0)
                print(f"Paused after {done}/63 cells. No full score.")
                return
            start = time.monotonic()
            before = os.times()
            summary = pipeline_for(argv).run()
            after = os.times()
            read_cells(summary, policy, group)
            _write(
                checkpoint,
                {
                    "argv": argv,
                    "wall_seconds": time.monotonic() - start,
                    "cpu_seconds": sum(after[:4]) - sum(before[:4]),
                    "result": summary,
                },
            )
            new += 1
        read_cells(summary, policy, group)
        shards.append(summary)
    result = aggregate(policy, experiment, shards, profile=profile)
    if profile and result != shards[0]:
        raise ValueError("Reassembled output disagrees with upstream profile")
    dest = out / ("profile_only.yaml" if profile else "stress_benchmark_results.yaml")
    if dest.exists():
        if yaml.safe_load(dest.read_text()) != result:
            raise ValueError(f"Refusing to replace different results in {dest}")
    else:
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(yaml.safe_dump(result, allow_unicode=True, sort_keys=False))
        tmp.replace(dest)
    print(spec["scope"], policy, dest, result["scores"], flush=True)
