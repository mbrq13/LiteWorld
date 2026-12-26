#!/usr/bin/env python3
"""Run from repository root with PYTHONPATH=$PWD/src. See docs/cc/CONTROLLERS.md."""

import argparse
import fcntl
import hashlib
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


def archived_profile(policy):
    record = json.loads((OUTPUT / "profile.json").read_text())
    path = OUTPUT / "profiles" / policy / "profile_only.yaml"
    if (
        record["upstream_tree_sha256"] != gauge.TREE
        or hashlib.sha256(path.read_bytes()).hexdigest()
        != record["policies"][policy]["profile_only_yaml_sha256"]
    ):
        raise ValueError(f"Profile provenance mismatch for {path}")
    return path


def verify_contract():
    """Inspect effective motor limits after dm_control assembles the terrain."""
    from robogauge.tasks import task_register
    from robogauge.utils.helpers import parse_args

    args = parse_args(["--task-name", "go2.flat", "--experiment-name", "cc_contract", "--headless"])
    pipeline = task_register.make_pipeline(args=args)
    pipeline.load()
    model = pipeline.sim.mj_model
    names = [
        f"go2/{leg}_{joint}_joint"
        for leg in ("FL", "FR", "RL", "RR")
        for joint in ("hip", "thigh", "calf")
    ]
    if (
        pipeline.sim.dof_names != names
        or model.opt.timestep != 0.002
        or model.actuator_ctrllimited.any()
        or model.actuator_forcelimited.any()
        or model.jnt_actfrclimited.any()
    ):
        raise ValueError("Changed MuJoCo model contract")


def verify_reference(path):
    """Check aggregation against an external 63-cell YAML. Never use it in a Gym run."""
    import yaml

    data = path.read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != "18e5372c169883c31b3fc27881069d6889542507cb1e44907ea0c8c4c8a3ef0e"
    ):
        raise ValueError("Expected published Lab 82.5k results")
    reference = yaml.safe_load(data)
    rows = gauge.unpack_cells(reference, gauge.FULL)
    argv = gauge.arguments("moe137", "cc_reference")
    argv[1] = "go2_lab_1.3.1"
    pipeline = gauge.pipeline_for(argv)
    pipeline.add_static_info("model_path", reference["model_path"])
    if pipeline.aggregate_results(list(rows.values())) != reference:
        raise ValueError("Published Lab 82.5k aggregation mismatch")
    print("Verified all 63 cells in the published Lab YAML. No simulation.")


def fixture(policy):
    """Record raw sensors, observations and actions from the official robot adapter."""
    from types import SimpleNamespace

    import numpy as np
    import torch
    from robogauge.tasks import task_register
    from robogauge.tasks.gauge.goal_data import GoalData, VelocityGoal
    from robogauge.tasks.robots import Go2, Go2MoE
    from robogauge.utils.logger import logger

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
    parser.add_argument(
        "--lab-reference", type=Path, help="optional published 82.5k YAML for verify"
    )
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
    if args.lab_reference and args.mode != "verify":
        parser.error("--lab-reference applies only to verify")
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
            verify_contract()
            if args.lab_reference:
                verify_reference(args.lab_reference)
            for policy in gauge.MODELS:
                path = archived_profile(policy)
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
            gauge.run(
                out,
                args.policy,
                f"cc_{args.name}_{args.policy}",
                profile=args.mode == "profile",
                limit=args.limit,
                reuse=archived_profile(args.policy) if args.reuse_profile else None,
            )


if __name__ == "__main__":
    main()
