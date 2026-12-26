"""Stage-based local runner. Each subprocess gets a fresh CUDA/worker context."""

import argparse
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/mpl").resolve()))
STAGES = "audit history gate pulse pilot pilot-fit full train test baseline skills transfer gauge alignment impulse profile report video verify".split()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=STAGES + ["all"])
    p.add_argument("--hours", type=float, default=24.0)
    args = p.parse_args()
    start = time.monotonic()
    if args.stage == "all":
        for step in STAGES:
            left = int(args.hours * 3600 - time.monotonic() + start)
            if left < 1:
                raise SystemExit("Wall budget exhausted")
            subprocess.run(
                ["timeout", "-k", "10", str(left), sys.executable, "-m", "liteworld.skills", step],
                check=True,
            )
        return
    from . import film, gate, learn, physical, pool, pulse, run, stats
    from .physical import DATA, OUT, RUN, write

    for d in (OUT, DATA, RUN):
        d.mkdir(parents=True, exist_ok=True)
    subprocess.run(["sha256sum", "--quiet", "-c", str(OUT / "protocol.sha256")], check=True)
    k = args.stage
    if k in ("pilot", "full"):
        saved = {
            x["seed"]
            for x in stats.read("pulse")
            if x["lead"] == "10" and x["saved"] == "1" and int(x["a"]) in pool.BANK
        }
        if len(saved) < 3:
            raise ValueError("Failed feasibility gate")
        pool.generate(k)
    elif k in ("pilot-fit", "train"):
        learn.train("pilot" if k == "pilot-fit" else "full")
    elif k in ("baseline", "skills", "transfer"):
        run.run(k)
    elif k == "test":
        from .diagnostics import diagnostics

        learn.test()
        diagnostics()
    elif k == "impulse":
        from .impulse import impulse

        subprocess.run(["sha256sum", "--quiet", "-c", str(OUT / "impulse.sha256")], check=True)
        impulse()
    elif k == "profile":
        from .profile import profile

        profile()
    elif k == "alignment":
        from .alignment import alignment

        alignment()
    elif k == "gauge":
        subprocess.run(["bash", "scripts/gauge_skills.sh"], check=True)
    else:
        {
            "audit": physical.audit,
            "history": film.historical,
            "video": film.comparison,
            "gate": gate.gate,
            "pulse": pulse.gate,
            "report": stats.report,
            "verify": stats.verify,
        }[k]()
    if k != "verify":
        r, c = resource.getrusage(0), resource.getrusage(-1)
        write(
            RUN / (k + "_timing.json"),
            dict(
                seconds=time.monotonic() - start,
                cpu=r.ru_utime + r.ru_stime + c.ru_utime + c.ru_stime,
                rss_mib=max(r.ru_maxrss, c.ru_maxrss) / 1024,
            ),
        )


if __name__ == "__main__":
    main()
