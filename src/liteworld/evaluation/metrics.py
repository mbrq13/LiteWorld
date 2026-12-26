import numpy as np

from liteworld.env.go2 import DT
from liteworld.evaluation.scenarios import PUSH


def metrics(ref, states, xyz, fall, pushed):
    # Count lost motion for the remainder of any failed episode.
    vel = np.zeros_like(ref, dtype=float)
    vel[: len(states)] = np.asarray(states)[:, :3]
    err = (vel - ref) ** 2
    vx, vy, yaw = np.sqrt(err.mean(0))
    score = np.sqrt((err @ [1, 1, 0.4]).mean())
    recovery = None
    if pushed:
        ok = (err @ [1, 1, 0.4]) < 0.22**2
        for i in range(PUSH + 1, min(60, len(states)) - 2):
            if ok[i : i + 3].all():
                recovery = round((i - PUSH) * DT, 3)
                break
    return dict(
        vx=vx,
        vy=vy,
        yaw=yaw,
        score=score,
        complete=int(not fall),
        fall=int(fall),
        forward_m=float(vel[:, 0].sum() * DT),
        distance_m=float(np.linalg.norm(xyz[-1, :2] - xyz[0, :2])),
        recovery_s=recovery,
        recovered=int(recovery is not None) if pushed else None,
        recovery_capped_s=(recovery or 2.3) if pushed else None,
    )
