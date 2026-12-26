"""Post-terminal sensitivity analysis. Never used for learning or official scoring."""

import csv

import numpy as np

from liteworld.cf.data import ROOT, course, restore
from liteworld.recovery.oracle import OUT, system, table


def check():
    sim = system()
    rows = []
    with (OUT / "attribution.csv").open() as f:
        for r in csv.DictReader(f):
            seed, t = int(r["seed"]), int(r["tick"])
            sim.begin(course(seed))
            with np.load(ROOT / "test" / f"{seed}.npz") as d:
                j = np.where(d["t"] == t)[0].item()
                cmd = d["u"][j, 0]
                restore(sim, t, [d[k][j] for k in ("integration", "memory", "last")])
                end = t + int(d["y"][j, 0, :, 14].sum())
            for i in range(t, end):
                _, _, _, e = sim.advance(i, cmd)
            assert e[1] and sim.height < 0.145
            x = sim.d.qpos[0]
            series = []
            for i in range(end, end + 10):
                _, _, _, e = sim.advance(i, cmd)
                series.append((sim.height, sim.rot[2, 2], *e))
            h, z, unstable, fall, hit = np.array(series).T
            rows.append(
                dict(
                    seed=seed,
                    tick=t,
                    end=end,
                    dx=sim.d.qpos[0] - x,
                    min_height=h.min(),
                    final_height=h[-1],
                    min_vertical=z.min(),
                    tipped=int(z.min() < 0.55),
                    contact=int(hit.any()),
                    clear_end=int(not fall[-1]),
                    stable_end=int(not unstable[-3:].any() and not hit.any()),
                )
            )
    table(OUT / "continuation.csv", rows)
