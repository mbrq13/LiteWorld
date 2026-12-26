"""Trace physical quantities omitted from the primary utility. Never change its weights."""

from unittest.mock import patch

import mujoco as mj
import numpy as np

from .screen import BASES, KINDS, OUT, log, metric, simulator, table, write
from .study import read

LIMITS = np.tile([23.7, 23.7, 45.43], 4)


def trace(s, kind, v, seed, a=0, b=0, ood=False):
    s.reset(kind, v, seed, ood=ood)
    torques = []
    step = mj.mj_step

    def instrument(m, d):
        step(m, d)
        torques.append(d.qfrc_actuator[6:].copy())

    speed = s.history()[-1, 6] / 2
    onset = s.metrics()["onset"]
    velocity = []
    yaw = []
    mu = []
    clearance = []
    contact = []
    floor = s.model.geom("floor").id
    feet = [s.model.geom(g).id for g in ("FL", "FR", "RL", "RR")]
    with patch.object(mj, "mj_step", instrument):
        for tick in range(185):
            s.run(tick + 1, {85: a, 105: b}.get(tick, 0))
            d = s.data
            if tick == onset - 1:
                start = d.qpos[:2].copy()
            if tick >= onset:
                foot = [c for c in d.contact if floor in c.geom and any(g in c.geom for g in feet)]
                contact.append(len(foot))
                mu.extend(c.friction[0] for c in foot)
                clearance.append(d.qpos[2] - d.mocap_pos[0, 2])
                velocity.append(d.qvel[:2].copy())
                mat = d.body("base_link").xmat.reshape(3, 3)
                yaw.append(np.arctan2(mat[1, 0], mat[0, 0]))
    torques = np.abs(np.array(torques)[10 * onset :])
    over = (torques > LIMITS).any(axis=1)
    error = np.linalg.norm(np.array(velocity) - [speed, 0], axis=1)
    return dict(
        key=seed,
        controller=s.controller,
        kind=kind,
        level=v,
        speed=speed,
        first=a,
        second=b,
        success=s.metrics()["success"],
        fall=s.metrics()["fall"],
        peak_nm=torques.max(),
        peak_ratio=(torques / LIMITS).max(),
        over_steps=over.sum(),
        min_clearance=min(clearance),
        air_ticks=contact.count(0),
        min_mu=min(mu, default=-1),
        dx=d.qpos[0] - start[0],
        dy=d.qpos[1] - start[1],
        abs_yaw=abs(yaw[-1]),
        world_error=error.mean(),
        final_world_error=error[-25:].mean(),
        energy=s.metrics()["energy"],
    ), np.array(metric(s))


def calibration_trace():
    from .film import load_data

    levels = read(OUT / "levels.json")
    rows = []
    for block in ("preflight", "calibration", "expansion"):
        data = load_data(block)
        for i, k in enumerate(data["kind"]):
            v = data["level"][i]
            seed = int(data["key"][i])
            if seed % 10000 >= 8 or (k != "sham" and v != levels[k][0]):
                continue
            s = simulator(int(data["c"][i]))
            row, m = trace(s, k, v, seed)
            # Secondary post-failure metrics changed in the amendment.
            np.testing.assert_array_equal(m[[0, 1, 4, 5, 6]], data["full"][i, 0, [0, 1, 4, 5, 6]])
            rows.append(row)
    assert len(rows) == 8 * (len(KINDS) + 1) * len(BASES)
    table(OUT / "physical_trace.csv", rows)
    log("physical_trace", rows=len(rows), steps=len(rows) * 1850, split="preflight and calibration")


def verify_amendment():
    from .screen import DATA

    original = DATA / "validation_original"
    if not original.exists():
        return
    count = 0
    for p in sorted(original.glob("*.npz")):
        with np.load(p) as old, np.load(DATA / "validation" / p.name) as new:
            for k in ("x", "key", "kind", "level", "c", "early"):
                np.testing.assert_array_equal(old[k], new[k])
            for k in ("short", "full"):
                for j in (0, 1, 4, 5, 6):
                    np.testing.assert_array_equal(old[k][:, :, j], new[k][:, :, j])
                live = old[k][:, :, 1].astype(bool)
                np.testing.assert_array_equal(old[k][live], new[k][live])
            count += len(old["key"])
    write(
        OUT / "amendment_check.json",
        dict(
            rows=count,
            branches=count * 13,
            exact_both_horizons=["success", "survival", "return", "fall", "onset"],
            survivors_all_fields_exact=True,
        ),
    )


if __name__ == "__main__":
    calibration_trace()
