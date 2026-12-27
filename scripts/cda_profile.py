"""Time paired CPU simulation on disposable development keys, without fitting or scoring."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import resource
import tempfile
from pathlib import Path
from time import monotonic


def single_thread():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def profile(workers):
    import numpy as np

    from liteworld.cc import screen, study

    levels = study.read(Path("results/cc/levels.json"))
    bank = tuple(study.read(Path("results/cc/architecture.json"))["bank"])
    # One fresh draw in each family, identical for both controllers and both probes.
    jobs = screen.jobs(900, levels, 1, bank)
    nominal = screen.jobs(900, levels, 1)
    start = monotonic()
    with mp.get_context("spawn").Pool(workers, initializer=single_thread) as pool:
        cold = screen.collect(pool, "nominal", nominal)
        warm = monotonic()
        first = study.first(pool, "first", jobs)
        second, _ = study.probes(pool, "second", jobs, {"noop": np.zeros(len(jobs), int)})
        end = monotonic()

    # Check matched paths, including the final outcome of the no-op continuation.
    for rows in (first, second):
        for field in ("key", "c", "kind", "level"):
            np.testing.assert_array_equal(rows[field], cold[field])
        np.testing.assert_array_equal(rows["full"][:, 0], cold["full"][:, 0])
    np.testing.assert_array_equal(first["x"], cold["x"])
    digest = hashlib.sha256()
    for data in (cold, first, second):
        for name in sorted(data):
            digest.update(data[name].tobytes())
    steps = int(first["steps"].sum() + second["steps"].sum())
    print(
        json.dumps(
            dict(
                workers=workers,
                cpus=sorted(os.sched_getaffinity(0)),
                cold_seconds=warm - start,
                warm_seconds=end - warm,
                warm_steps=steps,
                warm_steps_per_sec=steps / (end - warm),
                shard_bytes=sum(p.stat().st_size for p in screen.DATA.glob("*/*.npz")),
                max_child_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                payload_sha256=digest.hexdigest(),
            )
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    workers = parser.parse_args().workers
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < workers:
        parser.error("choose at most one worker per allowed CPU")
    os.sched_setaffinity(0, cpus[:workers])
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    with tempfile.TemporaryDirectory(prefix="cda-profile-") as root:
        os.environ["LW_CC_ROOT"] = root
        single_thread()
        profile(workers)


if __name__ == "__main__":
    main()
