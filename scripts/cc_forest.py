"""Two-panel recovery forest plot. Run directly with Matplotlib and NumPy.

Rows contain (mean, lower 95% bound, upper 95% bound) in percentage points.
The editable tables below reproduce the independent archive audit to 8 decimals.
Running cc_paper.py checks them against the raw branches before rendering.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

# Panel (a): pooled, CTS100 and MoE-CTS137 in each speed group.
SPEED = np.array([
    [ 5.17939815,  3.93518519,  6.39467593],  # Main
    [10.64814815,  8.21759259, 13.02083333],
    [-0.28935185, -0.86805556,  0.28935185],
    [ 4.45601852,  3.41435185,  5.43981481],  # Faster
    [ 8.91203704,  6.94444444, 10.76388889],
    [ 0.00000000, -0.69444444,  0.69444444],
])
# Panel (b): one row per disturbance, same order for each controller.
LABELS = ("Motor gain", "Payload", "Force", "Impulse", "Friction", "Floor drop")
KINDS = ("actuator", "payload", "force", "impulse", "friction", "support")
CTS = np.array([
    [46.52777778, 35.76388889, 56.94444444],
    [13.19444444,  4.16666667, 22.22222222],
    [ 3.12500000, -0.34722222,  6.94444444],
    [ 1.04166667,  0.00000000,  3.12500000],
    [ 0.00000000,  0.00000000,  0.00000000],
    [ 0.00000000,  0.00000000,  0.00000000],
])
MOE = np.array([
    [ 0.00000000,  0.00000000, 0.00000000],
    [ 0.00000000,  0.00000000, 0.00000000],
    [-1.38888889, -5.20833333, 1.73611111],
    [-0.34722222, -1.04166667, 0.00000000],
    [ 0.00000000,  0.00000000, 0.00000000],
    [ 0.00000000,  0.00000000, 0.00000000],
])

OUT = Path(__file__).resolve().parents[1] / "paper" / "figures"
SIZE = (7.16, 2.45)
PAD = 0.04
SERIES = (("Average", "D", "#1A1A1A", 4.5), ("CTS100", "o", "#2B5C8F", 4.2),
          ("MoE-CTS137", "s", "#C05A2B", 4.0))
STYLE = {
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
    "pdf.fonttype": 42, "font.size": 7.5, "axes.labelsize": 8, "text.color": "#222222",
    "axes.labelcolor": "#222222", "axes.spines.left": True, "axes.spines.bottom": True,
    "axes.spines.right": False, "axes.spines.top": False, "axes.edgecolor": "#333333",
    "axes.linewidth": 0.6, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "xtick.color": "#222222", "ytick.color": "#222222", "xtick.major.size": 2,
    "xtick.major.width": 0.6, "ytick.major.size": 0,
}


def archived(rows):
    """Return unrounded estimates and reject drift in the standalone data tables."""
    data = {(r["split"], r["controller"], r["kind"]):
            [100*r[k] for k in ("mean", "lo", "hi")] for r in rows}
    speed = [data[s, c, "all"] for s in ("id", "ood") for c in ("both", "cts", "moe")]
    panels = [np.array(speed)] + [np.array([data["id", c, k] for k in KINDS])
                                  for c in ("cts", "moe")]
    for recorded, editable in zip(panels, (SPEED, CTS, MOE)):
        np.testing.assert_allclose(recorded, editable, rtol=0, atol=5.1e-9)
    return panels


def axes(fig, bounds, limits, ticks):
    ax = fig.add_axes(bounds)
    ax.set(xlim=limits, xticks=ticks, ylim=(-.56, 5.56), yticks=range(6))
    ax.set_xlabel("Paired change in recovery (pp)", labelpad=2)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E0E0E0", ls="--", lw=.5, zorder=0)
    ax.axvline(0, color="#555555", lw=.8, zorder=1)
    return ax


def point(ax, row, y, series):
    _, marker, color, size = SERIES[series]
    mean, lo, hi = row
    if not (lo <= mean <= hi):
        raise ValueError(f"Invalid interval {row}")
    ax.errorbar(mean, y, xerr=[[mean-lo], [hi-mean]], fmt=marker, color=color,
                markersize=size, elinewidth=.95, capsize=2.2, capthick=.9,
                markeredgewidth=.9, lw=.95, zorder=3)


def render(speed=SPEED, cts=CTS, moe=MOE, out=OUT):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=SIZE, facecolor="white")
        left = axes(fig, [.13, .165, .296, .62], (-2.2, 14.5), [0, 4, 8, 12])
        right = axes(fig, [.617, .165, .354, .62], (-8, 60), [0, 15, 30, 45, 60])
        for x, title in [(.26, "(a) Recovery by speed and controller"),
                         (.765, "(b) Main test by disturbance")]:
            fig.text(x, .862, title, ha="center", va="center", size=8.5)
        handles = [Line2D([], [], marker=m, color=c, ms=s, lw=0, label=name,
                          markeredgewidth=.9) for name, m, c, s in SERIES]
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, .948),
                   frameon=False, ncol=3, fontsize=7.5, handletextpad=.4,
                   handlelength=1, columnspacing=1.8, borderpad=0)

        left.set_yticklabels([])
        left.axhline(2.5, ls="--", color="#BBBBBB", lw=.55, zorder=0)
        fig.text(.46, .809, "Δ (pp)", ha="center", size=7)
        for i, row in enumerate(speed):
            j, y = i % 3, 5-i
            point(left, row, y, j)
            label = SERIES[j][0] if j else ("Main" if i == 0 else "Faster")
            # A single left edge for group rows and one indent for controllers.
            trans = left.get_yaxis_transform()
            left.text(-.33 if j else -.395, y, label, transform=trans, va="center",
                      size=7.5, weight="normal" if j else "bold")
            # Separate integer and decimal parts to keep decimal points aligned.
            whole, frac = f"{row[0]:+.2f}".replace("-", "−").split(".")
            for text, align in [(whole, "right"), ("."+frac, "left")]:
                left.text(1.12, y, text, ha=align, va="center", size=7,
                          color="#222222", transform=trans)
        right.set_yticks(range(5, -1, -1), LABELS)
        for i, (a, b) in enumerate(zip(cts, moe)):
            y = 5-i
            if i % 2:
                right.axhspan(y-.5, y+.5, facecolor="#F5F6F7", zorder=-1)
            point(right, a, y+.16, 1)
            point(right, b, y-.16, 2)

        # Keep the tight bounding box at the requested physical paper size.
        dx, dy = (PAD / v for v in SIZE)
        fig.add_artist(Rectangle((dx, dy), 1-2*dx, 1-2*dy, transform=fig.transFigure,
                                 facecolor="none", edgecolor="none", lw=0))
        options = dict(bbox_inches="tight", pad_inches=PAD, dpi=600,
                       transparent=False, facecolor="white")
        fig.savefig(out / "effects.pdf", metadata={"CreationDate": None}, **options)
        fig.savefig(out / "effects.png", **options)
        plt.close(fig)


if __name__ == "__main__":
    render()
