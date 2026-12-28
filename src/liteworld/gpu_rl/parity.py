"""Compare independent closed loops across the two isolated Python environments."""

import sys

import numpy as np
import torch

from liteworld.campaign.watchdog import lock, persist

from .cli import GPU, Path
from .env import Env


def trajectory(backend):
    e = Env(10, backend)
    e.group.copy_(e.rows % 5)
    e.speed.copy_(0.5 + 0.03 * e.rows)
    e.leg.copy_(e.rows % 4)
    e.sign.copy_((e.rows % 2) * 2 - 1)
    e.onset.fill_(50)
    e.level.fill_(1.21)
    traj = []
    for _ in range(150):
        e.observe()
        _, f, _ = e.step(e.delta)
        p = e.p
        traj.append(
            torch.cat(
                (p.q, p.v, p.torque[:, 6:], e.error[:, None], f[:, None], e.success[:, None]), 1
            )
        )
    return torch.stack(traj).cpu().numpy()


if __name__ == "__main__":
    ref = Path(".cache/go2-ref.npy")
    if sys.argv[1] == "native":
        np.save(ref, trajectory("native"))
    else:
        with lock(GPU) as claim:
            if not claim:
                sys.exit(75)
            a = np.load(ref)
            b = trajectory("warp")
            assert np.isfinite(b).all()
            report = {}
            for step in (5, 50, 150):
                err = np.abs(a[:step] - b[:step])
                report[step] = dict(
                    q_mae=err[:, :, :19].mean(),
                    v_mae=err[:, :, 19:37].mean(),
                    torque_mae=err[:, :, 37:49].mean(),
                    tracking_mae=err[:, :, 49].mean(),
                    fall_disagreement=int((a[:step, :, 50].max(0) != b[:step, :, 50].max(0)).sum()),
                    success_disagreement=int(err[step - 1, :, 51].sum()),
                )
            print(report)
            persist(Path("results/gpu_rl/parity.json"), report)
