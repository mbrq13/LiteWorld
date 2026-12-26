"""Rebuild the three V2 figures from the numerical tables."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from liteworld.v2.data import OUT
from liteworld.v2.review import read

INK = "#122D43"
MUTED = "#456179"
SEA = "#007C70"
RUST = "#B5482D"
BLUE = "#325FBC"
GRID = "#DDE7EF"
ORDER = ["B0", "B3", "B4", "Depth", "V2-P", "Guard", "RiskOnly", "V2-V", "V2-R"]
CASES = ["id", "barrier", "ramp", "rough", "traction", "mixed"]


def base(title, subtitle, width=12, height=5.5):
    fig = plt.figure(figsize=(width, height))
    fig.text(0.055, 0.92, title, color=INK, fontsize=17, weight="bold")
    fig.text(0.055, 0.854, subtitle, color=MUTED, fontsize=10)
    return fig


def save(fig, key):
    fig.savefig(OUT / (key + ".png"), dpi=150, facecolor="white")
    plt.close(fig)


def figures():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": GRID,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "axes.axisbelow": True,
            "legend.frameon": False,
        }
    )
    s = {(r["method"], r["kind"]): r for r in read("final_summary.csv")}
    fig = base(
        "Course outcomes by controller",
        "Percentage of paired trials   /   success requires reaching the gate without a fall or a barrier contact",
        13,
        6,
    )
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.105, right=0.978, bottom=0.17, top=0.735, wspace=0.13)
    for j, (ax, key, title, color) in enumerate(
        zip(
            axes,
            ["success", "fall", "collision"],
            ["Success (%)", "Falls (%)", "Barrier contacts (%)"],
            [SEA, RUST, RUST],
        )
    ):
        a = np.array([[float(s[m, c][key]) * 100 for c in CASES] for m in ORDER])
        ax.imshow(
            a,
            cmap=LinearSegmentedColormap.from_list(key, ["#F1F5F8", color]),
            vmin=0,
            vmax=100,
            aspect="auto",
        )
        ax.set_xticks(
            range(6),
            ["ID", "Barrier", "Ramp", "Rough", "Traction", "Mixed"],
            rotation=30,
            ha="right",
        )
        ax.set_yticks(range(len(ORDER)), ORDER if j == 0 else [""] * len(ORDER))
        ax.tick_params(length=0, pad=8)
        ax.set_title(title, color=INK, loc="left", weight="bold", fontsize=12, pad=10)
        for (i, k), n in np.ndenumerate(a):
            ax.text(
                k,
                i,
                f"{n:.0f}",
                ha="center",
                va="center",
                color="white" if n >= 65 else INK,
                weight="bold" if i == 8 else "normal",
            )
    save(fig, "courses")
    rows = read("final_paired.csv")
    fig = base(
        "Paired differences from each comparator",
        "V2-R minus comparator   /   equal course weights   /   95% bootstrap intervals over paired seeds",
    )
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.12, right=0.975, bottom=0.14, top=0.725, wspace=0.25)
    for j, (ax, key, title) in enumerate(
        zip(
            axes,
            ["success", "fall", "effective_m"],
            ["Success (pp)  ↑", "Falls (pp)  ↓", "Effective progress (m)  ↑"],
        )
    ):
        ax.axvline(0, color=MUTED, ls="--", lw=1)
        ax.set_title(title, loc="left", color=INK, weight="bold", fontsize=11)
        for i, m in enumerate(ORDER[:-1]):
            r = next(
                r
                for r in rows
                if r["kind"] == "pooled"
                and r["metric"] == key
                and r["contrast"] == "V2-R minus " + m
            )
            a, lo, hi = np.array([float(r[k]) for k in ["mean", "lo", "hi"]]) * (
                1 if j == 2 else 100
            )
            ax.errorbar(
                a,
                i,
                xerr=[[max(0, a - lo)], [max(0, hi - a)]],
                fmt="o",
                color=SEA if j != 1 else RUST,
                capsize=4,
                lw=2,
            )
        ax.set_yticks(range(8), ORDER[:-1] if j == 0 else [""] * 8)
        ax.set_ylim(7.6, -0.6)
        ax.grid(axis="y", color=GRID)
    save(fig, "paired")
    fig = base(
        "What does the visual history predict?",
        "Held-out exploration   /   0.8 s horizon   /   first-event scores exclude windows after any earlier event of that type",
        12,
        5.1,
    )
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.135, right=0.97, bottom=0.13, top=0.715, wspace=0.24)
    events = read("test_first_event.csv")
    forecasts = read("test_forecast.csv")
    models = ["P", "V_shuffled", "current", "single", "noaux", "V25", "V"]
    names = [
        "Proprioception",
        "Shuffled depth",
        "Current only",
        "One step",
        "No geometry",
        "Visual 25k",
        "Visual 100k",
    ]
    for j, (ax, title) in enumerate(
        zip(axes, ["Forward RMSE (m/s)  ↓", "Collision AP  ↑", "Fall AP  ↑"])
    ):
        values = []
        for m in models:
            if j == 0:
                r = next(r for r in forecasts if r["model"] == m and r["lead"] == "0.8")
                values.append(float(r["vx"]))
            else:
                event = ["", "collision", "fall"][j]
                values.append(
                    float(next(r["ap"] for r in events if r["model"] == m and r["event"] == event))
                )
        ax.set_title(title, color=INK, weight="bold", loc="left", fontsize=11)
        bars = ax.barh(
            np.arange(len(models)), values, color=[BLUE] + ["#95ABBF"] * 5 + [SEA], height=0.63
        )
        ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9, color=INK)
        ax.set_yticks(range(7), names if not j else [""] * 7)
        ax.invert_yaxis()
        ax.set_xlim(0, [0.44, 1.0, 0.75][j])
        ax.grid(axis="x", color=GRID)
    save(fig, "forecasts")
