"""Assemble release metrics and vector figures from completed experiments."""

import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("runs/crs")
OUT = Path("results/crs")
FIGURES = Path("paper/figures")


def read(p):
    return json.loads(p.read_text())


def figure(calibration, effects, rows):
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "pdf.fonttype": 42,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.35))
    for name, color, style, label in (
        ("calibration", "#737373", ":", "Broad faults"),
        ("stress-calibration", "#365873", "-", "Coupled losses"),
        ("switch-calibration", "#925347", "--", "Stance continuation"),
    ):
        result = calibration[name]["pooled"]
        a.plot(
            [0, 15, 30, 45],
            list(np.asarray([result["success"][str(d)] for d in (0, 15, 30, 45)]) * 100),
            marker="o",
            color=color,
            linestyle=style,
            label=label,
            markersize=3,
        )
    a.set(
        xlabel="Fixed intervention (control ticks)",
        ylabel="Sustained recovery (%)",
        xticks=(0, 15, 30, 45),
        ylim=(64, 101),
        title="Independent calibration panels",
    )
    a.legend(
        frameon=False, loc="center right", bbox_to_anchor=(0.98, 0.61), fontsize=8, handlelength=1.4
    )
    budgets = ("24", "48", "96", "cap")
    points = [effects["sensitivity_vs_uniform"][key]["pooled"] for key in budgets]
    y = np.array([p["mean"] for p in points]) * 100
    lo = np.array([p["lo"] for p in points]) * 100
    hi = np.array([p["hi"] for p in points]) * 100
    b.errorbar(range(len(y)), y, yerr=[y - lo, hi - y], fmt="o", color="#365873", capsize=2)
    b.axhline(0, linewidth=0.7, color="#767676")
    b.set(
        xticks=range(len(y)),
        xticklabels=("24", "48", "96", "Step cap"),
        ylabel="Recovery difference (pp)",
        xlabel="Matched acquisition budget",
        title="Sensitivity minus uniform",
    )
    fig.subplots_adjust(left=0.11, right=0.98, top=0.84, bottom=0.25, wspace=0.45)
    fig.savefig(FIGURES / "crs_results.pdf")
    plt.close(fig)
    paths = defaultdict(list)
    for r in rows:
        if r["arm"].endswith(".cap"):
            paths[r["arm"].split(".")[0]].append(r)
    for k, values in paths.items():
        print(
            k,
            {
                m: float(np.mean([float(r[m]) for r in values]))
                for m in ("total_steps", "scenarios", "discordant_pairs", "conditional_weight_ess")
            },
        )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    calibration = {
        stage: read(ROOT / stage / "complete.json")["summary"]
        for stage in ("calibration", "stress-calibration", "switch-calibration")
    }
    (OUT / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")
    diagnostics = ROOT / "diagnostic"
    for source, target in (
        ("effects.json", "effects.json"),
        ("acquisition.csv", "acquisition.csv"),
        ("episodes.csv", "episodes.csv"),
        ("live_audit.json", "live_audit.json"),
        ("neural/curves.csv", "neural_curves.csv"),
        ("neural/episodes.csv", "neural_episodes.csv"),
        ("neural/effects.json", "neural_effects.json"),
        ("neural/progress.json", "neural_telemetry.json"),
    ):
        shutil.copyfile(diagnostics / source, OUT / target)
    backend = []
    for path in sorted((ROOT / "backend").glob("warp*.log")):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
        matched = next((x for x in rows if x.get("backend") == "mujoco_warp"), None)
        if matched:
            backend.append({**matched, **rows[-1]})
    (OUT / "warp_scaling.json").write_text(
        json.dumps(sorted(backend, key=lambda r: r["worlds"]), indent=2) + "\n"
    )
    with (OUT / "acquisition.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    figure(calibration, read(OUT / "effects.json"), rows)


if __name__ == "__main__":
    main()
