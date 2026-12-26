#!/usr/bin/env python3
"""Run from repository root with PYTHONPATH=$PWD/src. See docs/cc/CONTROLLERS.md."""

import argparse
import fcntl
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

from liteworld.cc import gauge

OUTPUT = Path("results/cc/gauge")
UPSTREAM = Path(".cache/cf/RoboGauge")


def fixture(policy):
    """Record raw sensors, observations and actions from the official robot adapter."""
    from types import SimpleNamespace

    import numpy as np
    import torch
    from robogauge.tasks.gauge.goal_data import GoalData, VelocityGoal
    from robogauge.tasks.robots import Go2, Go2MoE
    from robogauge.utils.logger import logger
    from robogauge.utils.task_register import task_register

    task = gauge.MODELS[policy][0] + ".flat"
    _, _, cfg = task_register.get_cfgs(task)
    logger.create("cc_fixture_" + policy, "fixture", console_output=False)
    robot = {"Go2": Go2, "Go2MoE": Go2MoE}[cfg.robot_class](cfg)
    robot.reset()
    frames = []
    with torch.no_grad():
        for i in range(8):
            phase = i * 0.25 + np.arange(12) * 0.4
            quat = np.array([1.0, 0.05 * i, -0.07, 0.02 * (3 - i)])
            imu = SimpleNamespace(
                quat=quat / np.linalg.norm(quat),
                ang_vel=np.array([0.2 * i, -0.3, 0.6 - 0.1 * i]),
            )
            joint = SimpleNamespace(
                pos=robot.default_dof_pos + 0.11 * np.sin(phase), vel=1.8 * np.cos(phase)
            )
            sim = SimpleNamespace(proprio=SimpleNamespace(imu=imu, joint=joint))
            cmd = [0.2 * i, -0.2, 0.4 * i - 0.5]
            goal = GoalData("velocity", VelocityGoal(cmd[0], cmd[1], ang_vel_yaw=cmd[2]))
            obs = robot.build_observation(sim, goal)
            target, _, _, _ = robot.get_action(obs)
            frames.append(
                {
                    "quat_wxyz": imu.quat.tolist(),
                    "gyro": imu.ang_vel.tolist(),
                    "q": joint.pos.tolist(),
                    "dq": joint.vel.tolist(),
                    "command": cmd,
                    "observation": obs.astype("f").tolist(),
                    "action": robot.last_action.tolist(),
                    "target": target.tolist(),
                }
            )
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["full", "profile", "verify", "fixtures"])
    parser.add_argument("--policy", choices=gauge.MODELS)
    parser.add_argument("--name", help="unique experiment slug, repeat to resume")
    parser.add_argument("--limit", type=int, help="stop after this many new full-grid cells")
    parser.add_argument(
        "--reuse-profile", action="store_true", help="include archived flat/wave 0.6"
    )
    args = parser.parse_args()
    launch = args.mode in ("full", "profile")
    if launch and not (args.policy and re.fullmatch("[A-Za-z0-9_-]+", args.name or "")):
        parser.error("profile/full require --policy and a simple --name")
    if args.mode != "full" and (args.limit is not None or args.reuse_profile):
        parser.error("--limit and --reuse-profile apply only to full")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.update(CUDA_VISIBLE_DEVICES="", MUJOCO_GL="glfw", PYGAME_HIDE_SUPPORT_PROMPT="1")
    sys.dont_write_bytecode = True
    gauge.check_tree(UPSTREAM)
    # The upstream log root is defined relative to robogauge/__init__.py. Copy
    # that package byte-for-byte so no writes can land in historical logs.
    with tempfile.TemporaryDirectory(dir=".cache", prefix="cc_gauge_") as scratch:
        stage = Path(scratch).resolve()
        shutil.copytree(
            UPSTREAM / "robogauge",
            stage / "robogauge",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        (stage / "resources").symlink_to((UPSTREAM / "resources").resolve())
        sys.path[:0] = [str(stage), str(Path(".cache/cf/deps").resolve())]
        import yaml

        if args.mode == "fixtures":
            print(json.dumps({name: fixture(name) for name in gauge.MODELS}, separators=(",", ":")))
            return
        if args.mode == "verify":
            for policy in gauge.MODELS:
                path = OUTPUT / "profiles" / policy / "profile_only.yaml"
                summary = yaml.safe_load(path.read_text())
                replay = gauge.aggregate(policy, "cc_verify_" + policy, [summary], profile=True)
                if replay != summary:
                    raise ValueError(f"Reaggregation mismatch {path}")
                print(f"Verified {policy} profile only, {len(gauge.PROFILE)} cells")
            return
        out = OUTPUT / "experiments" / args.name / args.policy
        out.mkdir(parents=True, exist_ok=True)
        with (out / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            (out / "logs").mkdir(exist_ok=True)
            (stage / "logs").symlink_to((out / "logs").resolve())
            archived = OUTPUT / "profiles" / args.policy / "profile_only.yaml"
            gauge.run(
                out,
                args.policy,
                f"cc_{args.name}_{args.policy}",
                profile=args.mode == "profile",
                limit=args.limit,
                reuse=archived if args.reuse_profile else None,
            )


if __name__ == "__main__":
    main()
