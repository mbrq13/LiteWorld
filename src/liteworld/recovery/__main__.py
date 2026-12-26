"""Local, stage-resumable recovery study."""

import argparse
import os
import resource
import subprocess
import sys
import time

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MPLCONFIGDIR", os.path.abspath(".cache/mpl"))
STAGES = "oracle forensics continuation acquire train baseline routes control predict residual report verify".split()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=STAGES + ["all"])
    p.add_argument("--hours", type=float, default=24)
    args = p.parse_args()
    start = time.monotonic()
    if args.stage == "all":
        for stage in STAGES:
            left = int(args.hours * 3600 - (time.monotonic() - start))
            if left <= 0:
                raise SystemExit("Budget exhausted")
            subprocess.run(
                [
                    "timeout",
                    "-k",
                    "10",
                    str(left),
                    sys.executable,
                    "-m",
                    "liteworld.recovery",
                    stage,
                ],
                check=True,
            )
        return
    from .oracle import OUT, RUN, write

    OUT.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    subprocess.run(["sha256sum", "--quiet", "-c", str(OUT / "protocol.sha256")], check=True)
    k = args.stage
    if k in ("oracle", "acquire"):
        from . import acquire, oracle

        (oracle if k == "oracle" else acquire).main()
    elif k == "forensics":
        from .forensics import check

        check()
    elif k == "continuation":
        from .continuation import check

        check()
    elif k == "residual":
        from .residual import run

        run()
    elif k == "routes":
        from .routes import run

        run()
    elif k in ("baseline", "control"):
        from .control import run

        run(k)
    elif k in ("predict", "train"):
        from .learn import diagnose, train

        (train if k == "train" else diagnose)()
    else:
        from .report import report, verify

        (report if k == "report" else verify)()
    if k != "verify":
        r = resource.getrusage(0)
        c = resource.getrusage(-1)
        t = dict(
            wall=time.monotonic() - start,
            cpu=r.ru_utime + r.ru_stime + c.ru_utime + c.ru_stime,
            peak_process_mib=max(c.ru_maxrss, r.ru_maxrss) / 1024,
        )
        write(RUN / (k + "_last.json"), t)
        if not (OUT / (k + "_time.json")).exists():
            write(OUT / (k + "_time.json"), t)
        print(k, t, flush=True)


if __name__ == "__main__":
    main()
