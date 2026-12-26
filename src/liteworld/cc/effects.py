"""Describe test timing and plot the planned paired estimates. No model fitting."""

import csv

import numpy as np

from .figures import BLUE, GRAY, GREEN, INK, RED, plt, style
from .film import load_data
from .report import PRIMARY
from .screen import BASES, OUT, table
from .study import read

LABELS = [
    ("heuristic", "Heuristic"),
    ("risk", "Risk only"),
    ("standard0", "Return"),
    ("standard1", "Return + ID"),
    ("direct0", "Gain"),
    ("direct1", "Gain + ID"),
    ("static", "GRU"),
    (PRIMARY, "GRU selective"),
    ("aggregate", "Aggregate"),
    ("aggregate-conservative", "Aggregate selective"),
    ("oracle", "Greedy hindsight"),
]


def timing(f):
    """Partition all trials by the first failure or the sustained endpoint."""
    fall, onset = f[:, 5], f[:, 6]
    survived = fall < 0
    success = f[:, 0].astype(bool)
    assert np.array_equal(survived, f[:, 1].astype(bool))
    assert np.all(success <= survived)
    counts = dict(
        before_onset=int(((fall >= 0) & (fall < onset)).sum()),
        onset_to_84=int(((fall >= onset) & (fall < 85)).sum()),
        tick_85_to_104=int(((fall >= 85) & (fall < 105)).sum()),
        from_105=int((fall >= 105).sum()),
        survived_missed=int((survived & ~success).sum()),
        success=int(success.sum()),
    )
    assert sum(counts.values()) == len(f)
    return counts


def failures():
    rows = []
    for split in ("id", "ood", "sham"):
        a, b = load_data(split + "1"), load_data(split + "2")
        choices = read(OUT / (split + "_choices.json"))
        for label, picks in choices.items():
            method, _, seed = label.partition("_")
            _, second, row = np.array(picks).T
            f = b["full"][row, second]
            baseline = a["full"][:, 0]
            np.testing.assert_array_equal(f[:, 6], baseline[:, 6])
            early = (baseline[:, 5] >= 0) & (baseline[:, 5] < 85)
            np.testing.assert_array_equal(f[early, 5], baseline[early, 5])
            for c, base in enumerate(BASES):
                for k in np.unique(a["kind"]):
                    mask = (a["c"] == c) & (a["kind"] == k)
                    rows.append(
                        dict(
                            split=split,
                            controller=base,
                            kind=k,
                            method=method,
                            seed=seed,
                            trials=int(mask.sum()),
                            **timing(f[mask]),
                        )
                    )
    table(OUT / "timing.csv", rows)


def effects():
    with (OUT / "summary.csv").open() as f:
        data = {
            (r["split"], r["method"]): r for r in csv.DictReader(f) if r["controller"] == "both"
        }
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 6), sharex=True, layout="constrained")
    for ax, split, title in zip(axes, ["id", "ood"], ["In distribution", "Faster commands"]):
        style(ax)
        ax.grid(visible=False)
        ax.grid(axis="x", color="#e5ebef")
        ax.axvline(0, color=GRAY, lw=1.1)
        ax.axvline(5, color=RED, ls="--", lw=1)
        ax.axhspan(6.6, 7.4, color="#ecf6f4", zorder=-2)
        ax.set_title(title, loc="left", weight="bold", color=INK, pad=12)
        ax.set_ylim(len(LABELS) - 0.45, -0.55)
        ax.set_yticks(range(len(LABELS)), [v if split == "id" else "" for _, v in LABELS])
        for i, (name, _) in enumerate(LABELS):
            row = data[split, name]
            lo, mean, hi = [100 * float(row[k]) for k in ("success_lo", "dsuccess", "success_hi")]
            color = GREEN if name == PRIMARY else GRAY if name == "oracle" else BLUE
            ax.hlines(i, lo, hi, lw=2.3, color=color)
            ax.scatter(mean, i, s=43, color=color, zorder=3)
            ax.text(
                1.02,
                i,
                f"{mean:+.2f}",
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="center",
                color=color,
                weight="bold" if name == PRIMARY else "normal",
            )
    fig.suptitle(
        "Change in sustained recovery vs frozen control",
        fontsize=17,
        color=INK,
        weight="bold",
        x=0.013,
        ha="left",
    )
    fig.supxlabel(
        "Percentage points    •    paired 95% intervals    •    dashed line at +5 pp",
        fontsize=11,
        color=GRAY,
    )
    fig.savefig(OUT / "effects.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    failures()
    effects()
