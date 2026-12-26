"""Paired tasks. Changes and pushes are exogenous, independent of commands."""

import numpy as np

from liteworld.env.go2 import NOMINAL

STEPS, CHANGE, PUSH = 80, 20, 36


def scenario(name, seed):
    r = np.random.default_rng(seed)
    refs = np.repeat(
        r.uniform([0.58, -0.32, -0.7], [1.15, 0.32, 0.7], (3, 3)), [20, 40, 20], axis=0
    )
    sign = r.choice([-1, 1])
    if name == "nominal":
        return refs, NOMINAL, NOMINAL, 0.0
    if name == "id":
        slope = r.uniform(-0.09, 0.09)
        after = (
            r.uniform(0.25, 0.6),
            r.uniform(1.8, 3.15),
            r.uniform(0.85, 1.27),
            r.uniform(0.69, 0.84),
            slope,
        )
        push = r.uniform(65, 103)
    elif name in ("shift", "slip", "load"):
        slope = r.uniform(0.105, 0.135)
        mu = r.uniform(0.26, 0.49) if name != "slip" else r.uniform(0.19, 0.34)
        gain = r.uniform(0.67, 0.82) if name != "load" else r.uniform(0.62, 0.76)
        after = (mu, r.uniform(3.25, 4.0), r.uniform(1.32, 1.47), gain, slope)
        push = r.uniform(110, 165)
    else:
        slope = r.uniform(0.105, 0.145)
        after = (
            r.uniform(0.14, 0.23),
            r.uniform(3.3, 4.4),
            r.uniform(1.32, 1.47),
            r.uniform(0.59, 0.67),
            slope,
        )
        push = r.uniform(110, 165)
        if name == "hard":
            push += 70
        elif name == "mild":
            push -= 45
        elif name != "ood":
            raise KeyError(name)
    return refs, (*NOMINAL[:4], slope), after, sign * push
