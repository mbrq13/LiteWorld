"""Rebuild the v0 article figures from the locked study and live demo frames."""

import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from cc_release_audit import ROOT, audit, load

PAPER = Path(__file__).resolve().parents[1] / "paper"
OUT = PAPER / "figures"
GRAY, BLUE, ORANGE = "#485766", "#0072B2", "#B64A00"
INK = "#18232c"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.3,
        "axes.labelsize": 8.5,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "text.color": INK,
        "axes.edgecolor": GRAY,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.55,
        "ytick.major.size": 0,
        "xtick.major.size": 2,
        "xtick.major.width": 0.55,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
    }
)


def save(fig, name, preview=False):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / (name + ".pdf"), dpi=360, metadata={"CreationDate": None})
    if preview:
        fig.savefig(OUT / (name + ".png"), dpi=210)
    plt.close(fig)


def interval(ax, item, y, color, symbol, scale=1):
    mean, lo, hi = [item[k] * scale for k in ("mean", "lo", "hi")]
    ax.errorbar(
        mean,
        y,
        xerr=[[mean - lo], [hi - mean]],
        fmt=symbol,
        color=color,
        markersize=4,
        lw=1,
        capsize=2,
        capthick=0.8,
    )


def scale_axis(ax, limits, ticks, title):
    ax.set(xlim=limits, xticks=ticks)
    ax.set_axisbelow(True)
    ax.grid(axis="x", linewidth=0.45, color="#d0d6dc")
    ax.axvline(0, color=GRAY, lw=0.8, zorder=1)
    ax.set_xlabel(title)


def effects():
    rows = {(r["split"], r["controller"], r["kind"]): r for r in audit()}
    fig = plt.figure(figsize=(7, 2.45))
    left, right = [fig.add_axes([x, 0.22, w, 0.61]) for x, w in [(0.14, 0.27), (0.655, 0.33)]]
    fig.text(0.01, 0.925, "a   Recovery by speed and controller", weight="bold", size=9)
    fig.text(0.513, 0.925, "b   Main test by disturbance", weight="bold", size=9)
    scale_axis(left, (-2, 14), [0, 4, 8, 12], "Paired change (pp)")
    scale_axis(right, (-8, 60), [0, 15, 30, 45, 60], "Paired change (pp)")
    for ax in (left, right):
        ax.set_ylim(-0.55, 5.55)
    left.axhline(2.5, lw=0.5, color="#bcc6cc")
    labels = []
    for i, split in enumerate(("id", "ood")):
        for j, c in enumerate(("both", "cts", "moe")):
            row = rows[split, c, "all"]
            y = 5 - i * 3 - j
            interval(left, row, y, [INK, BLUE, ORANGE][j], ["D", "o", "s"][j], 100)
            labels.append([["Main", "Faster"][i], "CTS100", "MoE-CTS137"][j])
            value = row["mean"] * 100
            left.text(
                14.2,
                y,
                f"{value:+.2f}" if value else "0.00",
                va="center",
                size=8,
                color=[INK, BLUE, ORANGE][j],
            )
    left.set_yticks(range(5, -1, -1), labels)
    for i in (0, 3):
        left.get_yticklabels()[i].set_weight("bold")
    kinds = ["actuator", "payload", "force", "impulse", "friction", "support"]
    for j, (c, color, marker) in enumerate([("cts", BLUE, "o"), ("moe", ORANGE, "s")]):
        for i, k in enumerate(kinds):
            interval(
                right, rows["id", c, k], 5 - i + (0.14 if j == 0 else -0.14), color, marker, 100
            )
        right.plot([], [], marker, color=color, label=["CTS100", "MoE-CTS137"][j], ms=4)
    right.set_yticks(
        range(5, -1, -1), ["Motor gain", "Payload", "Force", "Impulse", "Friction", "Floor drop"]
    )
    right.legend(frameon=False, loc="lower right", handletextpad=0.25)
    save(fig, "effects", True)


def horizon():
    data = json.loads((ROOT / "authority.json").read_text())
    fig = plt.figure(figsize=(3.37, 1.96))
    ax = fig.add_axes([0.237, 0.275, 0.73, 0.59])
    scale_axis(ax, (-0.014, 0.208), [0, 0.05, 0.1, 0.15, 0.2], "Utility gain at tick 185")
    for i, d in enumerate([*data["libraries"].values(), data["union"]]):
        info = d["pooled"]
        short = info["horizon"]["full_gain_of_short_choice"]
        full = info["gain"]["utility"]
        interval(ax, short, 4 - i + 0.12, ORANGE, "s")
        interval(ax, full, 4 - i - 0.12, BLUE, "o")
    ax.set(ylim=(-0.55, 4.55))
    ax.set_yticks(range(4, -1, -1), ["Command", "Joint", "Feedback", "Switch", "Retained"])
    for color, marker, label in [(ORANGE, "s", "135"), (BLUE, "o", "185")]:
        ax.plot([], [], marker, ms=4, color=color, label=label)
    fig.text(0.055, 0.918, "Selection horizon (tick)", fontsize=8.1)
    fig.legend(
        frameon=False,
        ncol=2,
        loc="upper right",
        bbox_to_anchor=(1, 1.034),
        columnspacing=0.7,
        handletextpad=0.1,
    )
    save(fig, "horizon")


def canvas(height):
    fig = plt.figure(figsize=(7, height))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 700), ylim=(0, 100 * height))
    ax.axis("off")
    return fig, ax


def frame(ax, method, tick, x, y, w, h):
    pixels = plt.imread(PAPER / "frames" / f"{method}_{tick}.png")
    n = pixels.shape[0]
    height = round(pixels.shape[1] * h / w)
    if height > n:
        raise ValueError("The requested crop would distort the original aspect ratio")
    top = min(round(n * 0.18), n - height)
    ax.imshow(
        pixels[top : top + height],
        extent=(x, x + w, y, y + h),
        aspect="auto",
        interpolation="lanczos",
    )


def recovery():
    fig, ax = canvas(3.31)
    with ZipFile(ROOT / "replay.zip") as z:
        a = load(z, "id1")
    pair = a["full"][(a["key"] == 7040003) & (a["c"] == 0)][0, [0, 6]]
    assert pair[:, 0].tolist() == [0, 1]
    for j, (name, label, color) in enumerate(
        [("cts", "CTS100", GRAY), ("liteworld", "+ LiteWorld", BLUE)]
    ):
        y = 216 - j * 91
        for i, tick in enumerate([85, 95, 130, 185]):
            frame(ax, name, tick, 99 + 151 * i, y, 148, 88)
        ax.text(93, y + 64, label, ha="right", color=color, weight="bold", size=9.5)
        ax.text(93, y + 42, ["Fall", "Success"][j], ha="right", color=color)
        ax.text(93, y + 23, f"{pair[j, 2]:.3f} m/s", ha="right", color=color)
    for i, label in enumerate(
        ["1.70 s   Decision", "1.90 s   Crouch", "2.60 s   After release", "3.70 s   Endpoint"]
    ):
        ax.text(173 + 151 * i, 317, label, ha="center", size=9, color=ORANGE if i == 1 else INK)
    d = np.genfromtxt(PAPER / "frames" / "clearance.csv", delimiter=",", names=True)
    np.testing.assert_array_equal(d["tick"], np.arange(186))
    trace = fig.add_axes([0.143, 0.125, 0.84, 0.237])
    for key, color, style, label in [
        ("cts", GRAY, "--", "CTS100"),
        ("liteworld", BLUE, "-", "+ LiteWorld"),
    ]:
        trace.plot(d["tick"] / 50, d[key], style, color=color, lw=1.2, label=label)
    trace.set(
        xlim=(1.4, 3.7),
        ylim=(0.135, 0.37),
        yticks=[0.16, 0.24, 0.32],
        xticks=[1.4, 1.7, 2, 2.4, 2.8, 3.2, 3.7],
        xlabel="Simulation time (s)",
    )
    trace.set_ylabel("Base height (m)")
    trace.axhline(0.16, lw=0.7, ls=":", color=INK)
    trace.axvline(pair[0, 6] / 50, lw=0.8, color=INK)
    trace.axvspan(85 / 50, 100 / 50, facecolor=ORANGE, alpha=0.10)
    trace.text(1.56, 0.179, "Loss", ha="right", size=8)
    trace.text(1.85, 0.332, "Crouch", ha="center", size=8, color=ORANGE)
    trace.text(2.1, 0.17, "Fall threshold", size=8)
    trace.legend(loc="upper right", ncol=2, frameon=False, fontsize=8)
    save(fig, "recovery")


def method():
    fig, ax = canvas(2.04)

    def label(x, y, s, c=INK, bold=False, size=8.6, align="center"):
        ax.text(
            x, y, s, va="center", ha=align, size=size, color=c, weight="bold" if bold else "normal"
        )

    def arrow(x, y, end, c=GRAY):
        ax.annotate("", (end, y), (x, y), arrowprops=dict(arrowstyle="->", lw=0.9, color=c))

    label(3, 193, "a   Matched rollouts in MuJoCo", bold=True, size=9.4, align="left")
    frame(ax, "cts", 85, 4, 88, 126, 90)
    label(67, 78, "Same snapshot")
    ax.plot([134, 150, 150, 150], [132, 132, 159, 104], color=GRAY, lw=0.9)
    for i, (name, color) in enumerate([("cts", GRAY), ("liteworld", BLUE)]):
        y = 159 - i * 55
        arrow(150, y, 170, color)
        label(225, y, ["Abstain", "Maneuver a"][i], color, True)
        arrow(276, y, 302, color)
        label(365, y, "Base controller c", color)
        arrow(428, y, 449, color)
        frame(ax, name, 185, 453, y - 25, 72, 50)
        label(548, y, [r"$G_0$", r"$G_a$"][i], color, size=11)
    ax.plot([565, 572, 572, 565], [159, 159, 104, 104], color=GRAY, lw=0.9)
    arrow(572, 132, 593)
    label(646, 162, "Fit targets", bold=True)
    label(646, 134, r"$G_a - G_0$", BLUE, size=12)
    label(646, 106, r"$1 - S_a$", ORANGE, size=12)
    ax.axhline(64, color="#b6c0c6", lw=0.6)
    label(3, 48, "b   At each scheduled decision", bold=True, size=9.4, align="left")
    label(79, 19, "10 frames + controller ID")
    arrow(156, 19, 176)
    label(248, 19, "GRU gain + MLP risk", BLUE, True)
    arrow(328, 19, 357)
    label(433, 19, "Risk filter + margin")
    arrow(506, 19, 533)
    label(616, 19, "Abstain or act for 0.30 s", bold=True)
    save(fig, "method", True)


if __name__ == "__main__":
    effects()
    horizon()
    recovery()
    method()
