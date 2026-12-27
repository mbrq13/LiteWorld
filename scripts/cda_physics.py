"""Small CPU-only diagnostic. See docs/cda/physics.md for the matched design."""

import argparse
import csv
from collections import defaultdict
from unittest.mock import patch

import mujoco as mj
import numpy as np
import torch

from liteworld.campaign.physics import (
    FIXED,
    LIMITS,
    SHAPED,
    ClippedSim,
    correction,
    demand_nm,
    stance_weight,
)
from liteworld.cc.sim import Sim
from liteworld.controllers.base import HOME

# Only development keys. Repeat the same draw at both motor losses.
CASES = {
    "actuator": (0.50, 0.60),
    "payload": (15,),
    "force": (165,),
    "impulse": (48,),
    "friction": (0.50,),
    "support": (0.04,),
    "sham": (0,),
}


def match(s, snap, metrics, history):
    current = s.snapshot()
    np.testing.assert_array_equal(current.integration, snap.integration)
    np.testing.assert_array_equal(s.history(), history)
    for name in snap.memory:
        np.testing.assert_array_equal(current.memory[name].numpy(), snap.memory[name].numpy())
    for x, y in zip(current.parameters, snap.parameters):
        np.testing.assert_array_equal(x, y)
    if s.metrics() != metrics:
        raise AssertionError("No-op score mismatch")


def continuation(s, name):
    # Instrument only the evaluator, outside the controller.
    step = mj.mj_step
    ctrl, torque = [], []

    def record(m, d):
        step(m, d)
        ctrl.append(d.ctrl.copy())
        torque.append(d.qfrc_actuator[6:].copy())

    with patch.object(mj, "mj_step", record):
        s.pulse(100, name)
        s.run(135)
        short = s.metrics()["success"]
        s.run(185)
    gain = s.model.actuator_gainprm[:, 0]
    np.testing.assert_allclose(torque, gain * np.clip(ctrl, -LIMITS, LIMITS), atol=1e-12)
    clipped = (np.abs(ctrl) > LIMITS).any(axis=1)
    tail = np.array(s.snapshot().trial.tail)
    return dict(
        action=name,
        short=short,
        **s.metrics(),
        yaw=tail[:, 1].mean(),
        upright=tail[:, 2].min(),
        clipped_pulse=clipped[:150].sum(),
        clipped_tail=clipped[150:].sum(),
        peak_ratio=(np.abs(torque) / LIMITS).max(),
    )


def scenario(s, kind, level, key):
    s.reset(kind, level, key)
    s.run(85)
    snap = s.snapshot()
    early = s.metrics()["fall"] >= 0
    rows = []
    for name in ("noop",) if early else FIXED + SHAPED:
        s.restore(snap)
        rows.append(
            dict(
                policy=s.controller,
                kind=kind,
                level=level,
                key=key,
                early=int(early),
                speed=snap.trial.speed,
                bearing=snap.trial.bearing,
                **continuation(s, name),
            )
        )
        if name == "noop":
            reference = s.snapshot(), s.metrics(), s.history()
    # Direct execution with no checkpoint, no pulse and no intermediate forwards.
    s.reset(kind, level, key)
    s.run(185)
    match(s, *reference)
    return rows


@torch.inference_mode()
def audit(policy):
    """Compare external sensors and a second copy of the released actor."""
    s = ClippedSim(policy)
    actor = ClippedSim(policy)._actors[policy]
    s.reset("actuator", 0.5, 11_000_999)
    s.run(85)
    snap = s.snapshot()
    s.run(185)
    nominal = s.snapshot(), s.metrics(), s.history()
    for name in SHAPED:
        s.restore(snap)
        actor.reset()
        for frame in s.history()[-6:-1]:
            actor(torch.from_numpy(frame)[None])
        last = snap.trial.last
        for tick in range(85, 102):
            d = s.data
            obs = np.r_[
                d.sensor("imu_gyro").data * 0.25,
                -d.site("imu").xmat.reshape(3, 3)[2],
                2 * snap.trial.speed,
                0,
                0,
                d.sensordata[:12] - HOME.astype(np.float32),
                0.05 * d.sensordata[12:24],
                last,
            ].astype(np.float32)
            np.testing.assert_array_equal(s.history()[-1], obs)
            out = actor(torch.from_numpy(obs)[None])
            action = (out if policy == "cts" else out[0])[0].numpy()
            target = HOME.astype(np.float32) + 0.25 * action
            pd = 20 * (target - d.qpos[7:]) - 0.5 * d.qvel[6:]
            np.testing.assert_allclose(demand_nm(obs, action), pd, atol=1e-5)
            last = action
            if tick < 100:
                delta = correction(name, obs, action)
                if np.max(np.abs(delta)) > 0.200001:
                    raise AssertionError("Excess joint correction")
                last = action + 4 * delta
            s.pulse(tick + 1, name if tick == 85 else "noop")
            np.testing.assert_array_equal(s.history()[-1, 33:], last)
            if tick == 91:
                mid = s.snapshot()
                s.run(105)
                s.restore(mid)
        # Compare segmented and uninterrupted pulses, including policy memory.
        stepped = s.snapshot(), s.metrics(), s.history()
        s.restore(snap)
        s.pulse(102, name)
        match(s, *stepped)
    s.reset("payload", 15, 11_000_999)
    s.run(90)
    s.restore(snap)
    s.pulse(185, "noop")
    match(s, *nominal)
    print(policy, "sensor, action and continuation checks passed")


def controls(_):
    for policy in ("cts", "moe"):
        audit(policy)
        # Isolate the effect of caps. Neither controller sees contact labels.
        uncapped, capped = Sim(policy), ClippedSim(policy)
        feet = [capped.model.geom(leg).id for leg in ("FL", "FR", "RL", "RR")]
        floor = capped.model.geom("floor").id
        for loss in CASES["actuator"]:
            pairs = []
            effort = [[], []]
            for key in range(11_000_000, 11_000_008):
                uncapped.reset("actuator", loss, key)
                uncapped.run(185)
                capped.reset("actuator", loss, key)
                capped.run(85)
                for tick in range(85, 100):
                    touching = {
                        int(g) for c in capped.data.contact if floor in c.geom for g in c.geom
                    }
                    obs = capped.history()[-1]
                    capped.run(tick + 1)
                    action = capped.history()[-1, 33:]
                    weights = stance_weight(demand_nm(obs, action))
                    for foot, w in zip(feet, weights):
                        effort[int(foot in touching)].append(w)
                capped.run(185)
                pairs.append((uncapped.metrics()["success"], capped.metrics()["success"]))
            print(
                policy,
                loss,
                "uncapped/capped",
                pairs,
                "mean gate off/on ground",
                [round(np.mean(v), 3) for v in effort],
            )


def collect(args):
    s = ClippedSim(args.policy)
    with open(args.output, "x", newline="") as f:
        writer = None
        for index, (kind, levels) in enumerate(CASES.items()):
            for level in levels:
                for i in range(args.count):
                    key = 11_000_000 + 100 * index + i
                    rows = scenario(s, kind, level, key)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                        writer.writeheader()
                    writer.writerows(rows)
                    f.flush()
                print(args.policy, kind, level, "complete", flush=True)


def summarize(args):
    print(
        "policy kind level n early short success survived pulse_clips tail_clips "
        "fixed_saves feedback_saves shaped_saves unique_shaped_saves"
    )
    for path in args.files:
        groups = defaultdict(lambda: defaultdict(dict))
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                groups[r["policy"], r["kind"], r["level"]][r["key"]][r["action"]] = r
        for label, draws in groups.items():
            baseline = []
            saves = []
            for bank in draws.values():
                noop = bank["noop"]
                baseline.append(noop)
                expected = ("noop",) if int(noop["early"]) else FIXED + SHAPED
                if tuple(bank) != expected:
                    raise ValueError("Incomplete scenario")
                winners = {a for a, r in bank.items() if int(r["success"])}
                if "noop" not in winners:
                    fixed = bool(winners.intersection(FIXED))
                    feedback = bool(winners.intersection(("catch", "level", "brace")))
                    shaped = bool(winners.intersection(SHAPED))
                    saves.append((fixed, feedback, shaped, shaped and not fixed))
            counts = [
                sum(int(r[k]) for r in baseline)
                for k in ("early", "short", "success", "survival", "clipped_pulse", "clipped_tail")
            ]
            print(*label, len(draws), *counts, *np.sum([(0,) * 4, *saves], axis=0))
            if args.actions:
                for a in FIXED[1:] + SHAPED:
                    delta = [
                        int(b[a]["success"]) - int(b["noop"]["success"])
                        for b in draws.values()
                        if a in b
                    ]
                    print(" ", a, "saves", delta.count(1), "harms", delta.count(-1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(required=True)
    run = cmds.add_parser("run")
    run.add_argument("policy", choices=("cts", "moe"))
    run.add_argument("output")
    run.add_argument("--count", type=int, choices=range(1, 17), default=8)
    run.set_defaults(func=collect)
    check = cmds.add_parser("audit")
    check.set_defaults(func=controls)
    summary = cmds.add_parser("summary")
    summary.add_argument("files", nargs="+")
    summary.add_argument("--actions", action="store_true")
    summary.set_defaults(func=summarize)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.func(args)


if __name__ == "__main__":
    main()
