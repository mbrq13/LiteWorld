"""Three figures derived entirely from the exported CSV files."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("results")
INK = "#162C43"
MUTED = "#50637B"
GRID = "#DFE7EE"
COLORS = dict(
    B0="#687991", B1="#976A3B", B2="#436BC7", B3="#00836F", B4="#8D59B1", Single="#D45B41"
)
CASES = ["nominal", "id", "shift", "slip", "load"]
LABELS = ["Nominal", "ID", "OOD · slope", "OOD · slip", "OOD · load"]


def read(key):
    with (ROOT / f"{key}.csv").open() as f:
        return list(csv.DictReader(f))


def title(fig, main, sub):
    fig.text(0.055, 0.92, main, color=INK, fontsize=17, weight="bold")
    fig.text(0.055, 0.86, sub, color=MUTED, fontsize=10)


def save(fig, key):
    fig.savefig(ROOT / f"{key}.png", dpi=165, facecolor="white")
    plt.close(fig)


def figures():
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": GRID,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.axisbelow": True,
            "legend.frameon": False,
        }
    )
    data = read("prediction")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    title(
        fig,
        "Forecast error over a free rollout",
        "Held-out exploration episodes   /   same observed start and future command sequence for every model",
    )
    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.24, top=0.70, wspace=0.28)
    for ax, key, axis in zip(
        axes,
        ["vx", "vy", "yaw"],
        ["Forward   ·   m/s", "Lateral   ·   m/s", "Yaw rate   ·   rad/s"],
    ):
        ax.set_title(axis, loc="left", weight="bold", fontsize=11)
        ax.grid(axis="y", color=GRID)
        for method in ["B2", "B3", "B4", "Single"]:
            sub = [d for d in data if d["method"] == method and d["stage"] == "full"]
            ax.plot(
                [float(d["horizon_s"]) for d in sub],
                [float(d[key]) for d in sub],
                marker="o",
                markersize=4,
                linewidth=2,
                label=method,
                color=COLORS[method],
            )
        ax.set_xlabel("Horizon (s)")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("RMSE")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4)
    save(fig, "prediction")

    data = read("final_paired")
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.7))
    title(
        fig,
        "Effect of adding history to MPC",
        "B3 minus B2   /   each point is a paired mean with a 95% episode bootstrap interval",
    )
    fig.subplots_adjust(left=0.15, right=0.965, bottom=0.19, top=0.72, wspace=0.22)
    for ax, metric, axis in zip(
        axes,
        ["score", "forward_m"],
        ["Tracking score   ·   lower is better", "Forward travel (m)   ·   higher is better"],
    ):
        ax.set_title(axis, loc="left", weight="bold", fontsize=11)
        ax.axvline(0, color="#8092A7", lw=1.2, ls="--")
        for i, case in enumerate(CASES):
            r = next(
                d
                for d in data
                if d["metric"] == metric and d["scenario"] == case and d["contrast"] == "B3-B2"
            )
            v, lo, hi = map(float, (r["mean"], r["lo"], r["hi"]))
            ax.errorbar(
                v,
                4 - i,
                xerr=[[v - lo], [hi - v]],
                fmt="o",
                color=COLORS["B3"],
                capsize=4,
                lw=2,
                markersize=7,
            )
        ax.set_yticks(range(5), LABELS[::-1] if metric == "score" else [""] * 5)
        ax.set_ylim(-0.55, 4.55)
        ax.grid(axis="y", color=GRID)
        ax.set_xlabel("Paired difference")
    save(fig, "paired")

    data = read("final_summary")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    title(
        fig,
        "Tracking and failure across conditions",
        "Mean per-episode score includes zero velocity after failure   /   fall rate counts episodes with height or tilt failure",
    )
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.21, top=0.72, wspace=0.28)
    for ax, metric, axis in zip(
        axes, ["score_mean", "fall_mean"], ["Tracking score", "Fall rate (%)"]
    ):
        ax.set_title(axis, loc="left", weight="bold", fontsize=11)
        for i, method in enumerate(COLORS):
            vals = [
                float(
                    next(d[metric] for d in data if d["method"] == method and d["scenario"] == case)
                )
                for case in CASES
            ]
            ax.bar(
                np.arange(5) + (i - 2.5) * 0.13,
                np.array(vals) * (100 if metric == "fall_mean" else 1),
                width=0.12,
                color=COLORS[method],
                label=method,
            )
        ax.set_xticks(range(5), ["Nominal", "ID", "Slope", "Slip", "Load"])
        ax.grid(axis="y", color=GRID)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=6)
    save(fig, "conditions")
