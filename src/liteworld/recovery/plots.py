"""Three figures. Keep raw counts and dependence visible in captions."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .report import OUT, read

COLORS = ["#117666", "#cc6921", "#4464a6", "#242849"]
LABELS = {
    "bank_saved": "Six commands",
    "pulse_saved": "Two pulses",
    "cem_saved": "CEM (8)",
    "union": "Any plan",
}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / (name + ".png"), dpi=170, bbox_inches="tight")
    plt.close(fig)


def draw():
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#27394b",
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "xtick.color": "#364556",
            "ytick.color": "#364556",
            "font.size": 10,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for j, (ax, field) in enumerate(zip(axes, ["fraction", "fixed"])):
        for (key, label), color in zip(LABELS.items(), COLORS):
            g = [r for r in read("lead_ci") if r["method"] == key]
            x = [int(r["ms"]) / 1000 for r in g]
            ax.plot(
                x,
                [100 * float(r[field]) for r in g],
                color=color,
                lw=2 if key == "union" else 1.4,
                label=label,
            )
            if not j and key == "union":
                ax.fill_between(
                    x,
                    *[[100 * float(r[k]) for r in g] for k in ["lo", "hi"]],
                    color=color,
                    alpha=0.12,
                )
        ax.set_title(
            "A    First-event windows"
            if j == 0
            else f"B    One window per source (n = {g[0]['fixed_n']})"
        )
        ax.set(xlabel="Seconds before incident", ylim=(-2, 103), xticks=[0.1, 0.5, 1, 1.5, 2])
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Sustained local saves (%)")
    axes[1].legend(frameon=False, fontsize=9)
    save(fig, "lead")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9))
    for arm, color in zip(("uniform", "focus", "active"), COLORS):
        rates = []
        for n in (48, 192):
            g = [
                float(r["concordance"]) * 100
                for r in read("predict")
                if r["arm"] == arm and int(r["sources"]) == n and r["event"] == "fall"
            ]
            rates.append(g)
        x = [0, 1]
        axes[1].errorbar(
            x, np.mean(rates, 1), np.std(rates, 1, ddof=1), capsize=4, color=color, marker="o"
        )
        g = [r for r in read("allocation") if r["arm"] == arm]
        axes[0].plot(
            x,
            [100 * int(r["mixed"]) / int(r["anchors"]) for r in g],
            label=arm.capitalize(),
            color=color,
            marker="o",
        )
    for ax, title in zip(axes, ["A    Discordant states (%)", "B    Test concordance (%)"]):
        ax.set_xticks([0, 1], ["48", "192"])
        ax.set(xlabel="Training episodes", xlim=(-0.2, 1.2))
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(frameon=False)
    save(fig, "yield")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for j, (ax, metric, title) in enumerate(
        zip(
            axes,
            ["success", "fall", "effective_m"],
            ["Success (pp)", "Fall rate (pp)", "Effective progress (m)"],
        )
    ):
        g = [r for r in read("paired") if r["metric"] == metric and r["kind"] == "all"]
        for i, r in enumerate(g):
            a, b, c = [float(r[k]) * (100 if j < 2 else 1) for k in ("lo", "mean", "hi")]
            ax.plot([a, c], [i, i], color=COLORS[2])
            ax.scatter(b, i, color=COLORS[2])
        ax.set_yticks(np.arange(len(g)), [r["other"] for r in g])
        ax.axvline(0, color="#555555", linestyle="--", lw=1)
        ax.set_title(title)
        ax.set_ylim(4.5, -0.5)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(
        "Active minus comparator   /   Paired 95% intervals", x=0.02, ha="left", fontweight="bold"
    )
    save(fig, "control")
