"""Replay archived outcomes. Remove one disturbance at a time from reset."""

import numpy as np

from liteworld.cf.data import ROOT, course, rollout
from liteworld.recovery.oracle import OUT, system, table


def check():
    sim = system()
    rows = []
    for k in range(730000, 730080):
        with np.load(ROOT / "test" / f"{k}.npz") as d:
            targets = d["y"]
            for j, t in enumerate(d["t"].tolist()):
                if not targets[j, 0, :, 10:12].any():
                    continue
                sim.begin(course(k))
                packed = [d[name][j] for name in ["integration", "memory", "last"]]
                for a, y in zip(d["u"][j], targets[j]):
                    np.testing.assert_array_equal(rollout(sim, t, packed, a, None), y)
                if d["events"][:t, 2].any() or not targets[j, 0, :, 10].any():
                    continue
                # Hold commands fixed, including the original pre-intervention trajectory.
                path = np.vstack([d["h"][1 : t + 1, -3:], np.tile(d["u"][j, 0], (6, 1))])
                row = dict(seed=k, tick=t)
                for label in ("factual", "no_push", "friction", "payload", "gain", "nominal"):
                    c = course(k)
                    p = list(c.physics)
                    if label in ("no_push", "nominal"):
                        c.push = 0.0
                    if label in ("friction", "nominal"):
                        p[0] = 1.0
                    if label in ("payload", "nominal"):
                        p[1], p[2] = 0.0, 1.0
                    if label in ("gain", "nominal"):
                        p[3] = 1.0
                    c.physics = tuple(p)
                    sim.begin(c)
                    for i, a in enumerate(path):
                        _, _, _, e = sim.advance(i, a)
                        if e[1:].any():
                            break
                    row[label] = int(not e[1:].any())
                    if label == "factual":
                        assert e[1] and i == t + int(targets[j, 0, :, 14].sum()) - 1
                rows.append(row)
    assert len(rows) == 33
    table(OUT / "attribution.csv", rows)
