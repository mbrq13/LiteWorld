"""RoboGauge Single, untouched upstream goals and physics. Run in isolated imports."""

import json
import multiprocessing as mp
import sys
from collections import deque

import numpy as np
import torch

from liteworld.skills.run import OUT, Switch, history_row, table, write


def install(p, log):
    build = p.robot.build_observation
    ctl = Switch("viable", 131)
    history = deque(maxlen=10)
    offset = np.zeros(3)
    last = np.zeros(3)
    tick = 0

    def adapt(sim, goal):
        nonlocal tick, last, offset
        obs = build(sim, goal)
        if p.first_reset:
            history.clear()
            ctl.a = ctl.i = ctl.cool = tick = 0
            last = np.zeros(3)
            offset[:] = 0
            return obs
        scale = np.array([2.0, 2.0, 0.25])
        ref = obs[6:9] / scale
        if tick % 5 == 0:
            a = sim.proprio
            s = np.r_[
                a.base.lin_vel[:2],
                a.imu.ang_vel[2],
                obs[3:5],
                a.imu.ang_vel[:2],
                0.30,
                a.base.lin_vel[2],
            ]
            h = history_row(s, a.joint.pos, a.joint.vel, p.robot.last_action, last)
            history.extend([h] * (1 if history else 10))
            u, *_ = ctl.choose(np.stack(history), ref, ref, None)
            offset = u - ref
        tick += 1
        bound = np.array([1.0, 1.0, 1.5])
        last = np.clip(ref + offset, -bound, bound)
        obs[6:9] = last * scale
        log.append(int(np.linalg.norm(last - ref) > 0.001))
        return obs

    p.robot.build_observation = adapt


def case(job):
    from robogauge.tasks import task_register
    from robogauge.utils.helpers import parse_args

    robot, mode, kind, seed = job
    key = "_".join(map(str, job))
    path = OUT / "gauge" / (key + ".json")
    if path.exists():
        return json.loads(path.read_text())
    mass, mu = [(0, 1.0), (1, 0.5), (2, 1.5)][seed]
    sys.argv = [
        "lw",
        "--task-name",
        f"{robot}.{kind}",
        "--seed",
        str(seed),
        "--level",
        "5",
        "--friction",
        str(mu),
        "--base-mass",
        str(mass),
        "--headless",
        "--experiment-name",
        "skill_" + key,
    ]
    p = task_register.make_pipeline(args=parse_args())
    log = []
    if mode == "skill":
        install(p, log)
    res, warn, err = p.run()
    # A physical roll is a scored benchmark failure, even when returned as an error.
    if err and not (
        str(err).startswith("[Roll Error]") and res["target_pos_velocity"]["success"]["mean"] == 0
    ):
        raise err
    rec = dict(
        robot=robot,
        method=mode,
        kind=kind,
        level=5,
        seed=seed,
        mass=mass,
        friction=mu,
        warning=str(warn),
        modified=sum(log),
        calls=len(log),
        error=str(err),
        official=res,
    )
    write(path, json.loads(json.dumps(rec, default=lambda x: x.item())))
    return rec


def run(mode):
    # Initialize upstream native modules in the parent, as in the pinned V3 runner.
    from robogauge.tasks import task_register
    from robogauge.utils.helpers import parse_args

    assert task_register is not None and callable(parse_args)
    torch.set_num_threads(1)
    jobs = [
        (robot, mode, k, s)
        for robot in ("go2", "go2_moe")
        for k in ("wave", "stairs_fd", "obstacle")
        for s in range(3)
    ]
    with mp.get_context("fork").Pool(2, maxtasksperchild=1) as pool:
        records = pool.map(case, jobs, chunksize=1)
    rows = []
    for r in records:
        r.setdefault("error", "None")
        scores = r.pop("official")["target_pos_velocity"]
        rows.append(dict(**r, **{k: v["mean"] for k, v in scores.items()}))
    table(OUT / f"gauge_{mode}.csv", rows)


if __name__ == "__main__":
    run(sys.argv[1])
