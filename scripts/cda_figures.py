"""Build publication figures from the archived campaign metric tables."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

POLICY = {"cts": ("CTS100", "#365873", "o"), "moe": ("MoE-CTS137", "#9a513e", "s")}
AXES = {
    "force": ("Sustained force", "Force (N)"),
    "actuator": ("Actuator gain", "Fractional loss"),
    "payload": ("Added payload", "Mass (kg)"),
    "friction": ("Friction", "Fractional loss"),
}


def load(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def calibration(path, output):
    data = load(path)
    fig, panels = plt.subplots(1, 4, figsize=(7.0, 2.15), sharey=True)
    for panel, (family, (label, xlabel)) in zip(panels, AXES.items()):
        panel.axhspan(20, 80, color="#eeeeee", zorder=0)
        for policy, (name, color, marker) in POLICY.items():
            rows = [r for r in data if r["family"] == family and r["controller"] == policy]
            panel.plot(
                [float(r["level"]) for r in rows],
                [100 * float(r["success"]) for r in rows],
                color=color,
                marker=marker,
                markersize=3,
                label=name,
            )
        panel.set(title=label, xlabel=xlabel, ylim=(-5, 105), yticks=[0, 25, 50, 75, 100])
    panels[0].set_ylabel("Frozen recovery (%)")
    fig.legend(*panels[0].get_legend_handles_labels(), loc="upper center", ncols=2, frameon=False)
    fig.subplots_adjust(top=0.76, bottom=0.24, left=0.085, right=0.98, wspace=0.23)
    fig.savefig(output)
    plt.close(fig)


def authority(path, output):
    data = load(path)
    fig, panels = plt.subplots(1, 2, figsize=(7, 2.25), sharey=True)
    locations = np.arange(len(AXES))
    for panel, (controller, (title, color, _)) in zip(panels, POLICY.items()):
        for i, (bank, marker) in enumerate((("fixed", "o"), ("duration", "s"))):
            values = {
                r["family"]: 100 * (float(r["oracle"]) - float(r["nominal"]))
                for r in data
                if r["library"] == bank and r["controller"] == controller
            }
            panel.plot(
                locations + (i - 0.5) * 0.16,
                [values[k] for k in AXES],
                marker=marker,
                markerfacecolor=color if i else "white",
                color=color,
                linestyle="none",
                label="45-tick options added" if i else "Existing bank",
            )
        panel.set(
            title=title, xticks=locations, xticklabels=["Force", "Gain", "Payload", "Friction"]
        )
        panel.axhline(0, color="#8d8d8d", linewidth=0.5, zorder=0)
    panels[0].set_ylabel("Oracle recovery gain (pp)")
    fig.legend(*panels[0].get_legend_handles_labels(), loc="upper center", ncols=2, frameon=False)
    fig.subplots_adjust(top=0.75, bottom=0.17, left=0.09, right=0.98, wspace=0.16)
    fig.savefig(output)
    plt.close(fig)


def learning(directory, output):
    pilot = json.loads((directory / "pilot.json").read_text())
    verdict = pilot["validation_gate"]
    validation = pilot["effects"]["validation"]
    early = json.loads((directory / "early_force.json").read_text())["effects"]
    residual = json.loads((directory / "residual_rl.json").read_text())["force"]
    panels = (
        (
            "Four-family pilot",
            [
                ("Paired success", validation[verdict["candidate"]]["success"]["pooled"]),
                ("Candidate risk", validation[verdict["comparator"]]["success"]["pooled"]),
                ("Prior LiteWorld", validation["liteworld"]["success"]["pooled"]),
            ],
        ),
        (
            "Early-force pilot",
            [
                ("Paired success", early["paired"]["recovery"]["pooled"]),
                ("Candidate risk", early["risk"]["recovery"]["pooled"]),
                ("Residual RL", residual["success"]["pooled"]),
            ],
        ),
    )
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.15), sharex=True)
    for (title, rows), axis in zip(panels, axes):
        for i, (name, estimate) in enumerate(rows):
            lo, mean, hi = (100 * estimate[field] for field in ("lo", "mean", "hi"))
            axis.errorbar(
                mean,
                i,
                xerr=[[mean - lo], [hi - mean]],
                fmt="o",
                markersize=4,
                color="#365873" if i == 0 else "#555555",
                capsize=2,
            )
        axis.axvline(0, color="#969696", linewidth=0.75, zorder=0)
        axis.axvline(5, color="#9a513e", linewidth=0.75, linestyle="--", zorder=0)
        axis.set(
            title=title,
            yticks=range(len(rows)),
            yticklabels=[r[0] for r in rows],
            ylim=(len(rows) - 0.5, -0.5),
            xlim=(-5.3, 5.6),
        )
    fig.supxlabel("Paired change from frozen recovery (percentage points)", y=0.025)
    fig.subplots_adjust(top=0.82, bottom=0.23, left=0.15, right=0.98, wspace=0.65)
    fig.savefig(output)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "font.size": 9,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "pdf.fonttype": 42,
            "axes.titlesize": 10,
        }
    )
    calibration(args.results / "calibration.csv", args.output / "cda_calibration.pdf")
    if (args.results / "authority.csv").exists():
        authority(args.results / "authority.csv", args.output / "cda_authority.pdf")
    if all(
        (args.results / name).exists()
        for name in ("pilot.json", "early_force.json", "residual_rl.json")
    ):
        learning(args.results, args.output / "cda_learning.pdf")


if __name__ == "__main__":
    main()
