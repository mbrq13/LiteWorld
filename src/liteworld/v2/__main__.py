"""Reproducible local V2 workflow. Each stage runs in a fresh process."""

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
for var in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[var] = "1"

STAGES = [
    "sensor",
    "pilot-data",
    "profile",
    "pilot-fit",
    "full-data",
    "subset",
    "fit",
    "validate",
    "calibrate",
    "branches",
    "evaluate",
    "diagnose",
    "plots",
    "video",
    "verify",
]


def main():
    parser = argparse.ArgumentParser(prog="python -m liteworld.v2")
    parser.add_argument("stage", choices=STAGES + ["all"])
    parser.add_argument("--hours", type=float)
    parser.add_argument(
        "--reselect",
        action="store_true",
        help="Remeasure camera and GPU settings in a fresh run without cached episodes",
    )
    args = parser.parse_args()
    stage = args.stage
    if stage == "all":
        hours = args.hours or json.loads(Path("configs/v2.json").read_text())["hours"]
        deadline = time.monotonic() + 3600 * hours
        for step in STAGES:
            print(step, flush=True)
            seconds = int(deadline - time.monotonic())
            if seconds <= 0:
                raise SystemExit("Budget exhausted. Run again to resume.")
            subprocess.run(
                [
                    "timeout",
                    "-k",
                    "10",
                    str(seconds),
                    sys.executable,
                    "-m",
                    "liteworld.v2",
                    step,
                    *(["--reselect"] if args.reselect and step in ("sensor", "profile") else []),
                ],
                check=True,
            )
        return
    from liteworld.v2.data import DATA, OUT, RUN, generate, profile_sensor, subset

    OUT.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    if stage == "sensor":
        if args.reselect and any(DATA.glob("*/*.npz")):
            raise ValueError("Use a fresh checkout before changing resolution")
        if args.reselect or not (OUT / "camera.json").exists():
            profile_sensor()
        else:
            print((OUT / "camera.json").read_text())
    if stage in ("pilot-data", "full-data"):
        generate(stage.split("-")[0])
    if stage == "profile":
        from liteworld.v2.train import profile

        if args.reselect or not (OUT / "profile.json").exists():
            profile()
        else:
            print((OUT / "profile.json").read_text())
    if stage in ("pilot-fit", "subset", "fit"):
        from liteworld.v2.train import train

        if stage == "subset":
            subset()
        train({"pilot-fit": "pilot", "subset": "subset", "fit": "full"}[stage])
    if stage in ("validate", "diagnose"):
        from liteworld.v2.diagnostics import diagnostics

        diagnostics("val" if stage == "validate" else "test")
    if stage == "calibrate":
        from liteworld.v2.control import CASES, evaluate, tune

        original = ["support" if c == "traction" else c for c in CASES]
        evaluate("difficulty", ["B0", "Depth"], original, range(510000, 510006))
        evaluate(
            "recheck",
            ["Depth", "B0"],
            ["ramp", "barrier", "traction", "mixed"],
            range(510000, 510010),
        )
        evaluate(
            "validation",
            ["V2-V", "V2-R", "RiskOnly", "Depth"],
            ["barrier", "ramp", "traction", "mixed"],
            range(520000, 520006),
        )
        tune()
    if stage == "branches":
        from liteworld.v2.branches import interventions

        interventions()
    if stage == "evaluate":
        from liteworld.v2.control import final

        final()
    if stage == "plots":
        from liteworld.v2.figures import figures

        figures()
    if stage == "video":
        from liteworld.v2.video import video

        video()
    if stage == "verify":
        from liteworld.v2.review import verify

        verify()


if __name__ == "__main__":
    main()
