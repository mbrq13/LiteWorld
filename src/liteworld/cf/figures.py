"""Three plots. All estimates come from the released CSVs."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from liteworld.cf.stats import OUT, read

ink, teal, red, blue = "#163349", "#008578", "#bd492b", "#3656a7"


def canvas(title, n=1):
    fig, axes = plt.subplots(1, n, figsize=(12, 5.9))
    fig.subplots_adjust(left=0.24, right=0.955, bottom=0.16, top=0.79, wspace=0.25)
    fig.text(0.04, 0.905, title, fontsize=17, fontweight="bold", color=ink)
    return fig, axes


def save(fig, name, caption):
    fig.text(0.04, 0.04, caption, color=ink, fontsize=10)
    fig.savefig(OUT / (name + ".png"), dpi=155)
    plt.close(fig)


def plots():
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#c1ccd4",
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "ytick.major.size": 0,
        }
    )
    f, a = canvas("Does counterfactual supervision improve action ordering?")
    rows = [r for r in read("allocation") if r["metric"] == "concordance"]
    a.axvline(0, color=ink, lw=1)
    for i, r in enumerate(rows):
        c = red if i == 2 else teal
        v, low, h = [100 * float(r[k]) for k in ("mean", "lo", "hi")]
        a.plot([low, h], [i, i], color=c, lw=2.5)
        a.scatter([v], [i], color=c, s=70)
        a.text(h + 0.6, i, f"{v:+.1f}", va="center", color=c, fontweight="bold")
    a.set_yticks(
        range(5),
        [
            "Direct − conventional",
            "Direct − unranked",
            "Direct − conventional¹",
            "Latent − conventional",
            "Hybrid − conventional",
        ],
    )
    a.set_ylim(4.6, -0.65)
    a.set_xlim(-21, 18)
    a.set_xlabel("Difference in concordance  (percentage points)")
    a.grid(axis="x", alpha=0.17)
    save(
        f,
        "ranking",
        "95% paired intervals across 80 source episodes.   ¹ Matched simulator budget, 15,456 windows per arm. Other arms use 30,000.",
    )
    f, a = canvas("Safety and progress under a common command envelope")
    f.subplots_adjust(left=0.10, right=0.95)
    rows = {r["method"]: r for r in read("internal_summary") if r["kind"] == "all"}
    offsets = {
        "B3": (-11, -22),
        "B4": (-55, -10),
        "B0": (-24, 12),
        "Depth": (-22, 12),
        "V2-R": (-13, 12),
        "V2-V": (-2, 13),
        "Guard": (-20, 11),
        "direct": (-39, 21),
        "ordinary": (-32, -24),
        "latent": (-20, -22),
        "hybrid": (-35, 10),
        "unranked": (10, 6),
    }
    front = sorted(
        (100 * float(r["fall"]), float(r["progress"]))
        for r in read("internal_pareto")
        if int(r["pareto"])
    )
    a.plot(*zip(*front), color=teal, lw=1, ls="--")
    for name, (dx, dy) in offsets.items():
        r = rows[name]
        x = 100 * float(r["fall"])
        y = float(r["effective_m"])
        c = (
            teal
            if (x, y) in front
            else blue
            if name in ("ordinary", "unranked", "direct", "hybrid", "latent")
            else ink
        )
        a.scatter(x, y, color=c, s=64)
        a.annotate(
            name,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            color=c,
            arrowprops=dict(arrowstyle="-", color=c, lw=0.6),
        )
    a.set(
        xlim=(6.8, 15.7),
        ylim=(3.32, 3.81),
        xlabel="Falls  (%)    ← fewer",
        ylabel="Effective progress  (m)    → more",
    )
    a.grid(alpha=0.17)
    save(
        f,
        "frontier",
        "Dashed line joins non-dominated methods. Slow falls outside the displayed range with 2.47 m progress and zero successes.",
    )
    f, axes = canvas("Paired control effects across two experiments", 2)
    contrasts = [
        ("direct", "ordinary"),
        ("direct", "unranked"),
        ("hybrid", "Depth"),
        ("hybrid", "Guard"),
        ("hybrid", "V2-R"),
    ]
    names = [
        "Direct − conventional",
        "Direct − unranked",
        "Hybrid − Depth",
        "Hybrid − Guard",
        "Hybrid − V2-R",
        "CEM direct − conventional",
        "CEM direct − Guard",
    ]
    for i, (ax, k) in enumerate(zip(axes, ["success", "fall"])):
        ax.axvline(0, color=ink, lw=1)
        rs = [r for r in read("internal_paired") if r["kind"] == "all" and r["metric"] == k]
        group = [next(r for r in rs if (r["left"], r["right"]) == pair) for pair in contrasts]
        group += [
            next(
                r
                for r in read("inside_paired")
                if r["kind"] == "all" and r["other"] == m and r["metric"] == k
            )
            for m in ["cem_ordinary", "Guard"]
        ]
        for j, r in enumerate(group):
            c = teal if j < 5 else blue
            x, low, h = [100 * float(r[key]) for key in ["mean", "lo", "hi"]]
            ax.plot([low, h], [j, j], color=c, lw=2)
            ax.scatter(x, j, s=45, color=c)
        ax.set_yticks(range(len(names)), names if not i else [""] * len(names))
        ax.set_ylim(6.6, -0.6)
        ax.set_title(["Success   → better", "Falls   ← better"][i], color=ink)
        ax.axhline(4.5, color="#ccd3dc")
        ax.set_xlabel("Percentage points")
        ax.grid(axis="x", alpha=0.15)
    save(
        f,
        "paired",
        "Paired 95% bootstrap intervals. Green covers six families. Blue is an exploratory follow-up on two families with fresh seeds.",
    )
