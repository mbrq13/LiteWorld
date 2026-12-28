"""Linux CLI. Run from the repository root."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/mpl").absolute()))
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"


def main():
    if sys.argv[1:2] == ["gpu-rl"]:
        from liteworld.gpu_rl.cli import main as gpu_main
        del sys.argv[1]
        return gpu_main()
    p = argparse.ArgumentParser(prog="liteworld")
    p.add_argument(
        "command",
        choices=["benchmark", "generate", "train", "evaluate", "predict", "visualize", "all"],
    )
    p.add_argument("--stage", choices=["pilot", "full"], default="full")
    p.add_argument(
        "--study",
        choices=["difficulty", "calibration", "validation", "fast", "final"],
        default="final",
    )
    p.add_argument("--models", nargs="+", choices=["plain", "ctx0", "ctx1", "ctx2", "single"])
    p.add_argument("--device", choices=["cuda", "cpu", "auto"], default="auto")
    p.add_argument("--hours", type=float, help="Time budget for the all command")
    p.add_argument("--video", action="store_true")
    args = p.parse_args()
    cfg = json.loads(Path("configs/experiment.json").read_text())
    Path("results").mkdir(exist_ok=True)
    cmd = args.command
    if cmd == "all":
        pipeline = [
            "benchmark",
            "generate --stage pilot",
            "train --stage pilot",
            "evaluate --study difficulty",
            "evaluate --study calibration",
            "generate",
            "train",
            "evaluate --study validation",
            "evaluate --study fast",
            "evaluate",
            "predict",
            "visualize --video",
        ]
        deadline = time.monotonic() + 3600 * (cfg["hours"] if args.hours is None else args.hours)
        for step in pipeline:
            # Keep CUDA context out of the forked data and planning workers.
            print(step, flush=True)
            remaining = int(deadline - time.monotonic())
            if remaining <= 0:
                raise SystemExit("Budget exhausted. Repeat all to resume.")
            subprocess.run(
                [
                    "timeout",
                    "-k",
                    "10",
                    str(remaining),
                    sys.executable,
                    "-m",
                    "liteworld.cli",
                    *step.split(),
                    "--device",
                    args.device,
                ],
                check=True,
            )
        for script in ["scripts/verify.py", "scripts/summarize.py"]:
            subprocess.run(
                [sys.executable, script], check=True, timeout=max(1, deadline - time.monotonic())
            )
    elif cmd == "benchmark":
        from liteworld.benchmark import benchmark

        benchmark()
    elif cmd == "generate":
        from liteworld.data.episodes import generate

        generate(args.stage, cfg["workers"])
    elif cmd == "train":
        from liteworld.models.train import train_all

        if args.stage == "pilot":
            cfg["evaluation_seeds"] = 20
        names = ["plain", "ctx0", "single"] + (["ctx1", "ctx2"] if args.stage == "full" else [])
        train_all(args.stage, cfg, args.models or names, args.device)
    elif cmd == "evaluate":
        from liteworld.evaluation.closed import METHODS, evaluate
        from liteworld.evaluation.report import aggregate

        studies = {
            "difficulty": (
                "pilot",
                ["B0", "B1", "B2", "B3"],
                ["nominal", "id", "mild", "ood", "hard"],
                range(70000, 70006),
            ),
            "calibration": ("pilot", ["B0", "B3"], ["shift", "slip", "load"], range(71000, 71010)),
            "validation": ("full", list(METHODS), ["id", "shift"], range(80000, 80004)),
            "final": (
                "full",
                list(METHODS),
                ["nominal", "id", "shift", "slip", "load"],
                range(90000, 90000 + cfg["evaluation_seeds"]),
            ),
        }
        studies["fast"] = studies["validation"]
        if args.study in ("fast", "final"):
            cfg.update(candidates=32, elite=4)
        stage, methods, cases, seeds = studies[args.study]
        if stage == "pilot":
            cfg["evaluation_seeds"] = 20
        evaluate(stage, cfg, args.study, methods, cases, seeds)
        aggregate(args.study)
    elif cmd == "predict":
        from liteworld.evaluation.report import predictive

        predictive(cfg)
    else:
        from liteworld.evaluation.figures import figures

        figures()
        if args.video:
            from liteworld.evaluation.video import video

            video(json.loads(Path("results/final_protocol.json").read_text())["cfg"])


if __name__ == "__main__":
    main()
