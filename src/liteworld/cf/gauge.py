"""Run upstream tasks unchanged. Only the copy fed into the policy may change."""

import json
import sys

import numpy as np
import torch
from robogauge.tasks import task_register
from robogauge.utils.helpers import parse_args

from liteworld.cf.data import OUT, write


def case(job):
    robot, method, kind, level, seed = job
    name = f"{robot}_{method}_{kind}_{level}_{seed}"
    path = OUT / "gauge" / (name + ".json")
    if path.exists():
        return
    mass, mu = [(0, 1.0), (1, 0.5), (2, 1.5)][seed]
    sys.argv = [
        "lw",
        "--task-name",
        f"{robot}.{kind}",
        "--seed",
        str(seed),
        "--level",
        str(level),
        "--friction",
        str(mu),
        "--base-mass",
        str(mass),
        "--headless",
        "--experiment-name",
        name,
    ]
    p = task_register.make_pipeline(args=parse_args())
    log = []
    if method != "base":
        from liteworld.cf.external import install

        install(p, log)
    res, warning, error = p.run()
    if error:
        raise error
    assert "target_pos_velocity" in res
    obj = dict(
        robot=robot,
        method=method,
        kind=kind,
        level=level,
        seed=seed,
        mass=mass,
        friction=mu,
        warning=str(warning),
        calls=len(log),
        interventions=int(np.sum(log)),
        official=res,
    )
    write(path, json.loads(json.dumps(obj, default=lambda x: x.item())))


def run(method):
    import multiprocessing as mp

    torch.set_num_threads(1)
    jobs = [
        (robot, method, kind, level, seed)
        for robot in ["go2", "go2_moe"]
        for kind in ["wave", "stairs_fd", "obstacle"]
        for level in [3, 8]
        for seed in range(3)
    ]
    with mp.get_context("fork").Pool(2, maxtasksperchild=1) as pool:
        pool.map(case, jobs, chunksize=1)


if __name__ == "__main__":
    run(sys.argv[1])
