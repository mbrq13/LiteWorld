"""Figures derived only from public tables."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .stats import OUT, read

colors = ["#187a71", "#e18635", "#415ca5", "#672577", "#a5393c"]


def save(f, name):
    f.tight_layout()
    f.savefig(OUT / (name + ".png"), dpi=170, bbox_inches="tight")
    plt.close(f)


def plots():
    plt.rcParams.update(
        {
            "axes.spines.right": False,
            "axes.spines.top": False,
            "font.size": 10,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "axes.labelcolor": "#203243",
        }
    )
    g = read("gate_summary")
    f, axes = plt.subplots(1, 2, figsize=(10.4, 3.8))
    for i, (key, label) in enumerate(
        zip(
            ["constant", "feedback", "joint", "mpc3", "mpc8"],
            ["Constant", "Analytic", "Joint", "MPC 0.3 s", "MPC 0.8 s"],
        )
    ):
        axes[0].bar(
            np.arange(3) + 0.15 * (i - 2),
            [int(r[key]) for r in g],
            0.14,
            label=label,
            color=colors[i],
        )
    rows = read("pulse")
    for j, d in enumerate([4, 7, 10, 0]):
        counts = [
            len(
                {
                    r["seed"]
                    for r in rows
                    if int(r["lead"]) == lead
                    and int(r["saved"])
                    and (not d or int(r["duration"]) == d)
                }
            )
            for lead in (1, 6, 10)
        ]
        axes[1].bar(
            np.arange(3) + 0.18 * (j - 1.5),
            counts,
            0.17,
            label=f"{d / 10:g} s" if d else "Union",
            color=colors[j],
        )
    for ax, title in zip(
        axes, ["A   First search (23 incidents)", "B   Released maneuvers (24 new incidents)"]
    ):
        ax.set_title(title)
        ax.set_xticks(range(3), [0.1, 0.6, 1.0])
        ax.set(xlabel="Lead before first event (s)", ylim=(0, 6))
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].set_ylabel("Local saves (count)")
    save(f, "feasibility")
    g = read("paired")
    f, axes = plt.subplots(1, 3, figsize=(11, 4.5), sharey=True)
    for ax, metric, title in zip(
        axes, ["success", "fall", "effective_m"], ["Success (pp)", "Fall rate (pp)", "Progress (m)"]
    ):
        rows = [r for r in g if r["kind"] == "all" and r["metric"] == metric]
        for i, r in enumerate(rows):
            lo, m, hi = [
                float(r[k]) * (1 if metric == "effective_m" else 100) for k in ("lo", "mean", "hi")
            ]
            ax.plot([lo, hi], [i, i], color=colors[0])
            ax.scatter(m, i, color=colors[0])
        ax.set_yticks(range(len(rows)), [r["other"] for r in rows])
        ax.axvline(0, ls="--", c="#555555", lw=0.9)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.15)
    f.suptitle(
        "Recoverability curriculum minus comparator   /   paired 95% intervals", x=0.02, ha="left"
    )
    save(f, "effects")
    g = read("perturb")
    f, axes = plt.subplots(1, 2, figsize=(10.4, 3.8))
    for i, m in enumerate(["Guard", "V2-R", "uniform", "failure", "viable"]):
        r = sorted([r for r in g if r["method"] == m], key=lambda x: float(x["force"]))
        pos = np.arange(4) + 0.15 * (i - 2)
        for ax, key in zip(axes, ("success", "fall")):
            ax.bar(pos, [float(x[key]) * 100 for x in r], 0.14, color=colors[i], label=m)
    for ax, title in zip(axes, ["A   Goal success (%)", "B   Historical fall rate (%)"]):
        ax.set_xticks(range(4), ["−190", "−110", "+110", "+190"])
        ax.set(xlabel="Lateral force over 100 ms (N)", ylim=(0, 105))
        ax.set_title(title)
    f.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0),
        frameon=False,
        ncol=5,
    )
    save(f, "forces")
