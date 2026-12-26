"""Read-only Stress audit from per-goal YAML. CSV to stdout, diagnostics to stderr.

No simulator, controller, launcher, or upstream scoring imports. Run with the
PyYAML and NumPy in configs/gauge.lock, as described in docs/cc/STRESS.md.
"""

import argparse
import csv
import hashlib
import json
import math
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

TERRAINS = "flat obstacle slope_bd slope_fd stairs_bd stairs_fd wave".split()
GRID = {(t, i / 10) for t in TERRAINS for i in range(2, 11)}
PROFILE = {("flat", 0.6), ("wave", 0.6)}
MODELS = {
    "cts100": ("go2", "go2_cts_max2_100k.pt"),
    "moe137": ("go2_moe", "go2_moe_cts_137k_0.6739.pt"),
}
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
QUANTILES = ("mean", "mean@25", "mean@50")
MAIN = "mean@50"
REVISION = "add2c7ee0185ea8fd93d242f86e1c8cac6e9913b"
TREE = "d4342ec49886224ccea796b8226fe929d8a1e336a4f6c9230605647587baf126"
NATIVE = "stress_benchmark_results.yaml"


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def unique(pairs):
    result = dict(pairs)
    check(len(result) == len(pairs), "duplicate mapping key")
    return result


class Loader(yaml.CSafeLoader):
    def construct_mapping(self, node, deep=False):
        return unique(self.construct_pairs(node, deep=deep))


def load(data):
    return yaml.load(data, Loader=Loader)


def read_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def profile_time(profile, record):
    """Reconcile the recorded profile times with the original GNU time report."""
    fields = {
        line.split(": ", 1)[0].strip(): line.split(": ", 1)[1]
        for line in (profile / "time.txt").read_text().splitlines()
        if ": " in line
    }
    elapsed = fields["Elapsed (wall clock) time (h:mm:ss or m:ss)"]
    wall = sum(float(x) * 60**i for i, x in enumerate(reversed(elapsed.split(":"))))
    cpu = float(fields["User time (seconds)"]) + float(fields["System time (seconds)"])
    check(
        fields["Exit status"] == "0"
        and round(wall, 2) == record["wall_seconds"]
        and round(cpu, 2) == record["cpu_seconds"],
        f"profile timing {profile}",
    )
    return wall, cpu


def log_files(directory):
    """Accept native logs/ or logs.tar.gz, without extracting files on disk."""
    folder = directory / "logs"
    if folder.is_dir():
        return {
            p.relative_to(folder): p.read_bytes()
            for p in folder.rglob("*")
            if p.name.endswith((".yaml", "stdout.log")) and p.is_file()
        }
    with tarfile.open(directory / "logs.tar.gz") as tar:
        return unique(
            [
                (Path(m.name), tar.extractfile(m).read())
                for m in tar
                if m.isfile() and m.name.endswith((".yaml", "stdout.log"))
            ]
        )


def value(field):
    return float(field.split(" ± ")[0])


def statistic(xs, level=0, *, variance=False):
    """The saved score is rounded after each stage. Spread is on unweighted inputs."""
    mean = float(np.mean(xs))
    if level:
        mean = 0.09 * (level - 1) + 0.19 * mean
    spread = float(np.var(xs) if variance else np.std(xs))
    return f"{mean:.4f} ± {spread:.4f}"


def goal_means(result, goals, level):
    """Rebuild BaseGauge summaries using full-precision goal metrics."""
    check(set(result) == set(goals) | {"terrain_name", "terrain_level", "summary"}, "goals")
    fields = {*METRICS, "quality_score"}
    if "target_pos_velocity" in goals:
        fields.add("success")
    out = {}
    for goal in goals:
        check(set(result[goal]) == fields, f"{goal} metric coverage")
        if goal == "target_pos_velocity":
            check(result[goal]["success"]["mean"] in (0.0, 1.0), "nonbinary search result")
    for name in fields | {"terrain_quality_score"}:
        weighted = name == "terrain_quality_score"
        src = "quality_score" if weighted else name
        out[name] = {}
        for q in ("mean",) if name == "success" else QUANTILES:
            xs = [result[g][src][q] for g in goals]
            check(all(0 <= x <= 1 for x in xs), f"invalid {name} {q}")
            out[name][q] = statistic(xs, level if weighted else 0)
    check(result["summary"] == out, "per-goal aggregation mismatch")
    return out


def seed_means(seeds, level):
    """Rebuild the Multi summaries in seed order, preserving failed seeds."""
    combined, weighted = {}, {}
    for name, fields in seeds[0].items():
        combined[name] = {}
        for q in fields:
            xs = [value(seeds[i][name][q]) for i in range(len(seeds))]
            combined[name][q] = statistic(xs)
            if name in METRICS or name == "success":
                weighted.setdefault(name, {})[q] = statistic(xs, level)
    return combined, weighted


def log_events(text, phase, counts):
    """Count only leaf log events. Multi repeats the same exceptions."""
    rolls = invalid = 0
    for line in text.splitlines():
        if " - multi_pipeline.py:" in line:
            continue
        if " - WARNING - " in line:
            if "Penetration detected!" in line:
                counts[phase + "_resets"] += 1
            elif "no matching foot contacts" in line:
                counts[phase + "_unmatched"] += 1
            else:
                raise ValueError(f"Unclassified warning {line}")
        if " - ERROR - " in line:
            if "[Roll Error]" in line:
                rolls += 1
            elif "Physics state is invalid. Warning(s) raised: mjWARN_BADQACC" in line:
                invalid += 1
            else:
                raise ValueError(f"Unclassified error {line}")
    check("Pipeline execution finished." in text, "unfinished seed")
    counts[phase + "_runs"] += 1
    counts[phase + "_rolls"] += rolls
    counts[phase + "_badqacc"] += invalid
    counts[phase + "_failed_runs"] += int(rolls + invalid > 0)
    return rolls + invalid == 0


def audit_logs(files, policy):
    """Recover each cell's level-search trials and evaluation groups from leaf records."""
    task, filename = MODELS[policy]
    model = "{ROBOGAUGE_ROOT_DIR}/resources/models/go2/" + filename
    groups = defaultdict(dict)
    statuses = defaultdict(dict)
    counts = defaultdict(Counter)
    records = [p.parent for p in files if p.name == "configs.yaml"]
    check(set(records) == {p.parent for p in files if p.name == "results.yaml"}, "unpaired logs")
    for d in records:
        cfg = load(files[d / "configs.yaml"])
        args, sim = cfg["args"], cfg["sim_cfg"]
        bot = cfg["robot_cfg"]["control"]
        gauge = cfg["gauge_cfg"]
        result = load(files[d / "results.yaml"])
        terrain, friction = result["terrain_name"], args["friction"]
        cell, seed = (terrain, friction), args["seed"]
        phase = {"level_search": "search", "level_eval": "eval"}[args["spawn_type"]]
        search = phase == "search"
        level = result["terrain_level"]
        goals = ["target_pos_velocity"] if search else ["max_velocity", "diagonal_velocity"]
        check(
            cell in GRID
            and args["task_name"] == f"{task}.{terrain}"
            and args["level"] == (level or None)
            and args["goals"] == goals
            and args["stress_benchmark"]
            and args["headless"]
            and args["num_processes"] == 1
            and args["seeds"] == list(range(5 if search else 3))
            and args["search_seeds"] == list(range(5))
            and args["base_mass"] == 0
            and gauge["assets"]["terrain_level"] == level
            and gauge["assets"]["terrain_name"] == terrain
            and gauge["metrics"]["metric_dt"] == 0.1
            and bot["model_path"] == model
            and bot["device"] == "cpu"
            and bot["control_dt"] == 0.02
            and sim["physics"]["simulation_dt"] == 0.002
            and sim["noise"]["enabled"]
            and sim["domain_rand"] == {"action_delay": True, "base_mass": 0, "friction": friction},
            f"wrong configuration {d}",
        )
        group = (cell, phase, level)
        check(seed in args["seeds"] and seed not in groups[group], f"seed coverage {d}")
        groups[group][seed] = goal_means(result, goals, level)
        ok = log_events(files[d / "stdout.log"].decode(), phase, counts[cell])
        statuses[group][f"Seed_{seed}_BaseMass_0_Friction_{friction}"] = ok

    cells = defaultdict(dict)
    for (cell, phase, level), seeds in groups.items():
        check(len(seeds) == (5 if phase == "search" else 3), f"seed count {cell}")
        summary, weighted = seed_means(seeds, level)
        cells[cell][phase, level] = {
            "success": statuses[cell, phase, level],
            "model_path": model,
            "terrain_name": cell[0],
            "terrain_level": level,
            "summary": summary,
            "terrain_weighted_summary": weighted,
        }

    # Cross-check every recomputed group against an independent native Multi file.
    def canonical(obj):
        return json.dumps(obj, sort_keys=True)

    saved = Counter(
        canonical(load(b)) for p, b in files.items() if p.name == "aggregated_results.yaml"
    )
    expected = Counter(canonical(group) for cell in cells.values() for group in cell.values())
    check(saved == expected, f"Multi mismatch in {policy}")
    levels = Counter()
    for cell, groups in cells.items():
        _, _, level, _ = resolve(cell, groups, model)
        if level is not None:
            chosen = (
                groups["search", level]
                if level
                else {
                    "terrain_name": cell[0],
                    "terrain_level": 0,
                    "model_path": model,
                }
            )
            levels[canonical(chosen)] += 1
    native_levels = Counter(
        canonical(load(b)) for p, b in files.items() if p.name == "level_search_results.yaml"
    )
    check(native_levels == levels, f"Level mismatch in {policy}")
    return cells, counts


def resolve(cell, groups, model):
    """Replay binary search using goal attainment, not the process completion flags."""
    terrain, friction = cell
    seen = {}
    if terrain == "flat":
        level = None
    else:
        low, high = 0, 10
        while low < high:
            test = (low + high + 1) // 2
            success = value(groups["search", test]["summary"]["success"]["mean"])
            seen[test] = round(5 * success)
            if success >= 0.8:
                low = test
            else:
                high = test - 1
        level = low
    used = {("search", n) for n in seen}
    row = None
    if level != 0:
        used.add(("eval", level or 0))
        row = groups["eval", level or 0].copy()
        check(row.pop("model_path") == model, cell)
    check(used == set(groups), f"extraneous trials {cell}")
    return f"{terrain}_{level}_baseMass0_friction{friction}", row, level, seen


def crosscheck(summary, cells, model):
    """Reconstruct terrain scores, variances, component summaries and the headline."""
    scores, robust = {}, {}
    components = defaultdict(list)
    zeros = 0
    for name in sorted({t for t, _ in cells}):
        qs = defaultdict(list)
        failed = 0
        for t, f in sorted(cells):
            if t != name:
                continue
            row = cells[t, f]
            if row is None:
                failed += 1
                continue
            for q in QUANTILES:
                qs[q].append(value(row["summary"]["terrain_quality_score"][q]))
                for metric in METRICS:
                    components[metric, q].append(value(row["terrain_weighted_summary"][metric][q]))
        zeros += failed
        scores[name] = float(np.mean(qs.get(MAIN, []) + [0.0] * failed))
        robust[name] = {
            q: statistic(xs + [0.0] * failed, variance=True) for q, xs in qs.items()
        } or None
    metrics = defaultdict(dict)
    for (metric, q), xs in components.items():
        metrics[metric][q] = statistic(xs + [0.0] * zeros)
    scores["benchmark"] = float(np.mean(list(scores.values())))
    check(summary["model_path"] == model and summary["summary"] == metrics, "metric summary")
    check(summary["robust_score"] == robust, "terrain means/variances")
    check(
        summary["scores"] == scores and summary["benchmark_score"] == scores["benchmark"], "scores"
    )
    return scores


def verify_source(saved, model, groups, keys):
    """Require the exact cells, including explicit nulls for searches that selected zero."""
    rows = {}
    expected = {"model_path", "summary", "scores", "benchmark_score", "robust_score"}
    for cell in keys:
        field, row, _, _ = resolve(cell, groups[cell], model)
        check(saved[field] == row, f"cell result mismatch {cell}")
        expected.add(field)
        rows[cell] = row
    check(set(saved) == expected, "unexpected coverage")
    return crosscheck(saved, rows, model)


def audit_policy(root, policy):
    directory = root / "experiments" / "stress01" / policy
    profile = root / "profiles" / policy
    task, name = MODELS[policy]
    model = "{ROBOGAUGE_ROOT_DIR}/resources/models/go2/" + name
    manifest = read_json(directory / "manifest.json")
    prior = read_json(root / "profile.json")
    record = prior["policies"][policy]
    sha = digest(profile / "profile_only.yaml")
    check(
        manifest
        == {
            "upstream": REVISION,
            "tree_sha256": TREE,
            "policy": policy,
            "experiment": f"cc_stress01_{policy}",
            "mujoco": "3.2.3",
            "torch": "2.5.1+cu121",
            "scope": "full",
            "reuse_profile_sha256": sha,
        },
        f"manifest {policy}",
    )
    check(
        prior["upstream"] == REVISION
        and prior["upstream_tree_sha256"] == TREE
        and prior["mujoco"] == manifest["mujoco"]
        and prior["torch"] == manifest["torch"]
        and sha == record["profile_only_yaml_sha256"]
        and digest(profile / "logs.tar.gz") == record["log_archive_sha256"],
        "profile hashes",
    )
    paths = {(t, f): directory / f"{t}_{f}.json" for t, f in GRID - PROFILE}
    check(set(directory.glob("*.json")) == {*paths.values(), directory / "manifest.json"}, "shards")
    full = load((directory / NATIVE).read_bytes())
    logs = log_files(directory)
    archived = log_files(profile)
    groups, counts = audit_logs(logs, policy)
    reused, earlier = audit_logs(archived, policy)
    check(set(groups) == GRID - PROFILE and set(reused) == PROFILE, f"source coverage {policy}")
    groups.update(reused)
    counts.update(earlier)
    profile_summary = load((profile / "profile_only.yaml").read_bytes())
    verify_source(profile_summary, model, groups, PROFILE)
    check(
        [load(b) for p, b in archived.items() if p.name == NATIVE] == [profile_summary],
        "profile YAML differs from archive",
    )
    native = [load(b) for p, b in logs.items() if p.name == NATIVE]
    check(len(native) == len(paths) + 1 and native.count(full) == 1, "native Stress output count")
    scores = verify_source(full, model, groups, GRID)
    rows = []
    wall, cpu = profile_time(profile, record)
    events = Counter()
    for cell in sorted(GRID):
        terrain, friction = cell
        _, row, level, search = resolve(cell, groups[cell], model)
        if cell in paths:
            shard = read_json(paths[cell])
            argv = (
                f"--task-name {task} --experiment-name cc_stress01_{policy}_{terrain}_{friction} "
                f"--stress-benchmark --stress-terrain-names {terrain} --num-processes 1 "
                f"--seeds 0 1 2 --search-seeds 0 1 2 3 4 --frictions {friction} --headless"
            )
            check(shard["argv"] == argv.split(), f"shard arguments {cell}")
            check(native.count(shard["result"]) == 1, f"missing native output {cell}")
            verify_source(shard["result"], model, groups, {cell})
            for key in ("wall_seconds", "cpu_seconds"):
                check(0 < shard[key] < math.inf, f"invalid {key} {cell}")
            wall += shard["wall_seconds"]
            cpu += shard["cpu_seconds"]
        events.update(counts[cell])
        rows.append(
            {
                "policy": policy,
                "terrain": terrain,
                "friction": friction,
                "source": "profile" if cell in PROFILE else "stress01",
                "level": level,
                "search_level_and_pass_count": "|".join(f"{k}={v}" for k, v in search.items()),
                "terrain_quality_mean_at_50": value(row["summary"]["terrain_quality_score"][MAIN])
                if row
                else 0.0,
                **{
                    m: value(row["terrain_weighted_summary"][m][MAIN]) if row else 0.0
                    for m in METRICS
                },
                **{
                    f"{phase}_{kind}": counts[cell][f"{phase}_{kind}"]
                    for phase in ("search", "eval")
                    for kind in ("runs", "rolls", "badqacc", "failed_runs", "resets", "unmatched")
                },
            }
        )
    print(
        json.dumps(
            {
                "policy": policy,
                "sha256": digest(directory / NATIVE),
                "scores": scores,
                "summary": full["summary"],
                "failed_searches": sum(row["level"] == 0 for row in rows),
                "wall_seconds": round(wall, 2),
                "cpu_seconds": round(cpu, 2),
                "events": events,
            },
            indent=2,
            ensure_ascii=False,
        ),
        file=sys.stderr,
    )
    return rows


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--gauge", type=Path, default=Path("results/cc/gauge"))
    root = args.parse_args().gauge
    rows = [row for policy in MODELS for row in audit_policy(root, policy)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
