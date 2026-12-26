"""Generate calibration curves and decompose hindsight opportunities."""

import csv

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

from .film import load_data
from .screen import BASES, KINDS, OUT, table
from .study import read

INK = "#152f44"
BLUE = "#225fad"
GREEN = "#00806d"
RED = "#b64126"
GRAY = "#587082"
LABELS = (
    "Impulse (N s)",
    "Force (N)",
    "Friction loss (fraction)",
    "Added mass (kg)",
    "Motor gain loss (fraction)",
    "Support drop (m)",
)
SHORT = ("Impulse", "Force", "Friction", "Mass", "Motor", "Support")


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelcolor=GRAY, pad=6)
    ax.grid(axis="y", color="#dbe3e7", lw=0.8)
    ax.set_axisbelow(True)


def calibration():
    with (OUT / "calibration.csv").open() as f:
        rows = list(csv.DictReader(f))
    levels = read(OUT / "levels.json")
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.3), layout="constrained")
    fig.suptitle(
        "Frozen-policy calibration     /     sustained success",
        fontsize=18,
        color=INK,
        weight="bold",
        x=0.015,
        ha="left",
    )
    for kind, label, ax in zip(KINDS, LABELS, axes.flat):
        g = sorted([r for r in rows if r["kind"] == kind], key=lambda r: float(r["level"]))
        x = [float(r["level"]) for r in g]
        style(ax)
        ax.axhspan(0.2, 0.8, color="#f3f6f8", zorder=-2)
        ax.axvline(levels[kind][0], color=RED, ls="--", lw=1.3, label="Locked level")
        for c, color, title, marker in zip(
            BASES, [BLUE, GREEN], ["CTS100", "MoE-CTS137"], ["o", "x"]
        ):
            ax.plot(
                x,
                [float(r[c]) for r in g],
                color=color,
                marker=marker,
                markerfacecolor="white",
                ms=7,
                mew=1.5,
                lw=1.7,
                label=title,
            )
        ax.set_title(label, loc="left", weight="bold", color=INK, pad=9, fontsize=12)
        ax.set(ylim=(-0.07, 1.07), yticks=[0, 0.2, 0.5, 0.8, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        if kind == "impulse":
            ax.legend(frameon=False, ncol=1, loc="lower left", fontsize=10)
    fig.savefig(OUT / "calibration.png", dpi=165)
    plt.close(fig)


def diagnostic():
    d = load_data("validation")
    r = read(OUT / "authority.json")
    libraries = r["libraries"]
    f = d["full"]
    nominal = f[:, 0]
    rows = []
    for name, lib in libraries.items():
        actions = np.array(lib["actions"])
        winner = actions[f[:, actions, 4].argmax(1)]
        winner[d["early"]] = 0
        m = f[np.arange(len(winner)), winner]
        for c, base in enumerate(BASES):
            for k in KINDS:
                ix = (d["c"] == c) & (d["kind"] == k)
                a, b = nominal[ix], m[ix]
                saved = b[:, 0] > a[:, 0]
                rows.append(
                    dict(
                        controller=base,
                        kind=k,
                        library=name,
                        n=len(a),
                        fall_before_onset=int(((a[:, 5] >= 0) & (a[:, 5] < a[:, 6])).sum()),
                        early=int(d["early"][ix].sum()),
                        nominal_success=int(a[:, 0].sum()),
                        nominal_survival=int(a[:, 1].sum()),
                        success=int(b[:, 0].sum()),
                        from_fall=int((saved & (a[:, 1] == 0)).sum()),
                        from_tracking_miss=int((saved & (a[:, 1] == 1)).sum()),
                        survival_only=int(((b[:, 1] > a[:, 1]) & ~saved).sum()),
                        rate=float((winner[ix] != 0).mean()),
                        gain=float((b[:, 4] - a[:, 4]).mean()),
                    )
                )
    table(OUT / "rescues.csv", rows)
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12, 4.9), layout="constrained", gridspec_kw=dict(width_ratios=[1.25, 1])
    )
    for ax in (left, right):
        style(ax)
        ax.grid(visible=False)
        ax.grid(axis="x", color="#e5ebef")
        ax.invert_yaxis()
    for i, (base, col) in enumerate(zip(BASES, [BLUE, GREEN])):
        y = np.arange(6) + 0.32 * (i - 0.5)
        row = [r["frozen"]["cells"][k][base] for k in KINDS]
        left.barh(
            y,
            [m["mean"]["success"] for m in row],
            height=0.29,
            color=col,
            label=("CTS100", "MoE-CTS137")[i],
        )
    left.set(yticks=np.arange(6), yticklabels=SHORT, xlim=(0, 1))
    left.xaxis.set_major_formatter(PercentFormatter(1, 0))
    left.set_title("Frozen sustained success", color=INK, loc="left", weight="bold", pad=16)
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False)
    names = []
    for j, (name, lib) in enumerate(libraries.items()):
        names.append(name.capitalize())
        for i, (base, col) in enumerate(zip(BASES, [BLUE, GREEN])):
            ci = lib["by_controller"][base]["gain"]["success"]
            y = j + 0.25 * (i - 0.5)
            right.hlines(y, 100 * ci["lo"], 100 * ci["hi"], color=col, lw=2)
            right.scatter(100 * ci["mean"], y, color=col, s=48, zorder=3)
    right.set(yticks=np.arange(4), yticklabels=names, ylim=(3.5, -0.5))
    right.axvline(5, ls="--", color=RED, label="5 pp pooled screening threshold")
    right.set_title(
        "Hindsight gain (pp) and paired 95% intervals", loc="left", color=INK, weight="bold", pad=16
    )
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False)
    fig.savefig(OUT / "authority.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    calibration()
    diagnostic()
