"""Build publication figures from the archived campaign metric tables."""

import argparse
import csv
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


if __name__ == "__main__":
    main()
