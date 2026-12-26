"""Supplemental fully crossed impulse experiment with a no-push counterpart."""

import json

from liteworld.skills.run import OUT, RUN, SEEDS, episode, parallel, scenario, table, write

FORCES = [0, -190, -110, 110, 190]
METHODS = ["Guard", "V2-R", "analytic", "viable"]


def jobs():
    return [
        (k, force, m, f)
        for k in range(1070000, 1070012)
        for force in FORCES
        for m in METHODS
        for f in (SEEDS if m == "viable" else [0])
    ]


def task(seed, force):
    c = scenario(seed, "id")
    c.physics = (0.65, 1.5, 1.0, 0.90, 0.0)
    c.change = 14
    c.impact = 30
    c.push = force
    c.kind = "impulse"
    return c


def path(job):
    return RUN / "impulse" / ("_".join(map(str, job)) + ".json")


def one(job):
    if path(job).exists():
        return
    k, force, m, f = job
    record = episode(("cts150", k, "impulse", m, f), task=task(k, force))
    write(path(job), record)


def impulse():
    items = jobs()
    parallel(one, items)
    table(OUT / "impulse.csv", [json.loads(path(job).read_text()) for job in items])
