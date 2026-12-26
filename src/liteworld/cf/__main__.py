"""Independent stages. CUDA is never initialized in the parent of a simulation worker."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/mpl").resolve()))
stages = "pilot generate audit pilot-fit sources fit cost validate oracle baselines learned transfer diagnose inside cost-control external stats plots video verify".split()


def main():
    cfg = json.loads(Path("configs/cf.json").read_text())
    p = argparse.ArgumentParser(prog="python -m liteworld.cf")
    p.add_argument("stage", choices=stages + ["all"])
    p.add_argument("--hours", type=float, default=cfg["budget_hours"])
    p.add_argument("--refit", action="store_true", help="For the isolated refit script only")
    args = p.parse_args()
    if args.refit and (
        args.stage != "all" or not Path.cwd().as_posix().endswith("/.cache/cf/refit")
    ):
        p.error("Use scripts/refit_cf.sh for isolated retraining")
    k = args.stage
    if k == "all":
        end = time.monotonic() + 3600 * args.hours
        for stage in stages:
            if args.refit and stage == "verify":
                import hashlib

                paths = [
                    p
                    for folder in ["full", "v2", "cf"]
                    for p in sorted(Path("runs", folder).glob("*.pt"))
                    if not p.name.endswith(".last.pt")
                ]
                Path("results/cf/weights.sha256").write_text(
                    "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in paths)
                )
            left = int(end - time.monotonic())
            if left < 1:
                raise SystemExit("Budget exhausted")
            subprocess.run(
                ["timeout", "-k", "10", str(left), sys.executable, "-m", "liteworld.cf", stage],
                check=True,
            )
        return
    from liteworld.cf.data import OUT, RUN, generate

    for folder in [RUN, OUT]:
        folder.mkdir(exist_ok=True, parents=True)
    if k in ("pilot", "generate"):
        generate("pilot" if k == "pilot" else "full", cfg["workers"])
    elif k == "sources":
        from liteworld.cf.data import sources

        sources(cfg["workers"])
    elif k == "audit":
        from liteworld.cf.data import audit_splits

        audit_splits()
    elif k == "cost-control":
        from liteworld.cf.budget import compare

        compare()
    elif k in ("pilot-fit", "fit", "cost"):
        from liteworld.cf.budget import train_budget
        from liteworld.cf.train import train

        if k == "cost":
            train_budget()
        else:
            train(k == "pilot-fit")
    elif k == "oracle":
        from liteworld.cf.oracle import oracle

        oracle()
    elif k == "diagnose":
        from liteworld.cf.evidence import contrasts, diagnose

        diagnose("val")
        diagnose("test")
        contrasts()
    elif k == "external":
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            [
                str(Path(".cache/cf/deps").resolve()),
                str(Path(".cache/cf/RoboGauge").resolve()),
                str(Path("src").resolve()),
            ]
        )
        subprocess.run(["sha256sum", "--quiet", "-c", str(OUT / "gauge_assets.sha256")], check=True)
        for mode in ["base", "filter"]:
            subprocess.run([sys.executable, "-m", "liteworld.cf.gauge", mode], env=env, check=True)
    elif k == "inside":
        from liteworld.cf.inside import run

        run()
    elif k == "validate":
        from liteworld.cf.trials import validate

        validate()
    elif k in ("baselines", "learned", "transfer"):
        from liteworld.cf.trials import jobs, suite

        mode = json.loads((OUT / "selection.json").read_text())["selected"]
        suite(k, jobs(k, mode), cfg["workers"])
    elif k == "stats":
        from liteworld.cf.stats import external, internal

        internal()
        internal(True)
        external()
    elif k == "plots":
        from liteworld.cf.figures import plots

        plots()
    elif k == "video":
        from liteworld.cf.video import video

        video()
    elif k == "verify":
        from liteworld.cf.verify import verify

        verify()


if __name__ == "__main__":
    main()
