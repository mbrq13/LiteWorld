"""Separate trigger recall, choice quality and true intervention benefit on the finite bank."""

import json

import numpy as np

from liteworld.skills.learn import ARMS, BASE, DATA, SEEDS, chosen, dataset, policy, tag
from liteworld.skills.physical import OUT, table


def diagnostics():
    pool = []
    for n in (32, 160):
        for arm in ARMS:
            steps = 0
            indices = []
            for k in range(BASE[0], BASE[0] + n):
                with np.load(DATA / f"{k}.npz") as d:
                    i = chosen(d, arm, k)
                    steps += 50 * (4 + len(d["events"]) + 6 * 8 * 16)
                    for j in i:
                        indices.append(dict(arm=arm, n=n, seed=k, state=j, tick=d["t"][j]))
            x, y = dataset(0, arm, n)
            y = y.numpy()
            pool.append(
                dict(
                    arm=arm,
                    n=n,
                    selected=len(x),
                    steps=steps,
                    updates=40 * len(x) // 48,
                    bad=int(y[:, 0, 1].sum()),
                    saves=int((y[:, 0, 1] * y[:, :, 2].max(1)).sum()),
                    mean_gap=np.mean(y[:, :, 0].max(1) - y[:, 0, 0]),
                )
            )
            table(OUT / f"starts_{arm}_{n}.csv", indices)
    table(OUT / "curricula.csv", pool)
    cfg = json.loads((OUT / "selection.json").read_text())
    x, y = dataset(2)
    y = y.numpy()
    output = []
    decisions = []
    for arm in ARMS:
        for seed in SEEDS:
            p, g, r = policy(tag(arm, seed, 160, cfg["mode"]), x)
            for j in range(len(x)):
                decisions.append(
                    dict(
                        arm=arm,
                        fit=seed,
                        seed=BASE[2] + j // 6,
                        state=j % 6,
                        greedy=p[j],
                        selected=p[j] if g[j] >= cfg["threshold"] else 0,
                        gain=g[j],
                        risk=r[j],
                    )
                )
            for label, condition in [
                ("greedy", p != 0),
                ("risk", r >= 0.25),
                ("predict", g >= cfg["threshold"]),
            ]:
                idx = np.where(condition, p, 0)
                result = y[np.arange(len(x)), idx]
                unsafe = y[:, 0, 1] > 0
                possible = unsafe & (y[:, :, 2].max(1) > 0)
                output.append(
                    dict(
                        arm=arm,
                        seed=seed,
                        gate=label,
                        states=len(y),
                        possible=sum(possible),
                        rescued=sum(possible & (result[:, 2] > 0)),
                        missed=sum(possible & (idx == 0)),
                        acted=sum(idx != 0),
                        adverse=sum(~unsafe & (result[:, 1] > 0)),
                        delta_utility=np.mean(result[:, 0] - y[:, 0, 0]),
                    )
                )
    table(OUT / "choices.csv", output)
    table(OUT / "decisions.csv", decisions)
