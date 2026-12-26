"""Read-only, single-history deployment and independent replay verification."""

import hashlib

import numpy as np

from . import learn
from .screen import ACTIONS, BASES, OUT, metric, simulator, table
from .study import SEEDS, WEIGHTS, read, require_bank


class Selector:
    """Takes ten policy inputs and a controller identity. Returns a global action ID.

    Call at ticks 85 and 105 only, while the episode remains live.
    The simulator owns failure detection. No branch outcomes enter this API.
    """

    def __init__(self, seed, arm="static"):
        if arm not in ("static", "aggregate") or seed not in SEEDS:
            raise ValueError("Unknown fit")
        deploy = read(OUT / "deployment.json")
        require_bank(deploy, read(OUT / "authority.json")["bank"])
        self.bank = tuple(deploy["bank"])
        self.params = deploy["calibration"][f"{arm}_{seed}"]

        def fetch(name):
            path = WEIGHTS / f"{name}_{seed}.pt"
            if hashlib.sha256(path.read_bytes()).hexdigest() != deploy["weights"][path.name]:
                raise ValueError("Unexpected model digest")
            if read(path.with_suffix(".json"))["bank"] != deploy["actions"]:
                raise ValueError("Checkpoint bank mismatch")
            return learn.load(path)

        self.utility = fetch(arm)
        self.risk = fetch(arm + "_risk")

    def __call__(self, history, controller):
        x = np.asarray(history, dtype=np.float32)[None]
        c = np.array([BASES.index(controller)])
        scores = learn.predict(self.utility, x, c)
        probs = learn.predict(self.risk, x, c)
        return self.bank[int(learn.choose(scores, probs, self.params)[0])]


def replay(selector, kind, level, key, c, ood=False):
    s = simulator(c)
    s.reset(kind, level, key, ood=ood)
    actions = {}
    for t in (85, 105):
        s.run(t)
        actions[t] = 0 if s.metrics()["fall"] >= 0 else selector(s.history(), BASES[c])
        s.run(t + 15, actions[t])
    s.run(185)
    return actions, np.array(metric(s))


def verify():
    from .film import load_data

    rows = []
    for split in ("id", "ood", "sham"):
        a, b = load_data(split + "1"), load_data(split + "2")
        choices = read(OUT / (split + "_choices.json"))
        for arm in ("static", "aggregate"):
            for seed in SEEDS:
                selector = Selector(seed, arm)
                u, v, j = np.array(choices[f"{arm}-conservative_{seed}"]).T
                for c, base in enumerate(BASES):
                    for k in np.unique(a["kind"]):
                        mask = (a["c"] == c) & (a["kind"] == k)
                        # First example, then first active one where available.
                        ids = np.flatnonzero(mask)
                        acted = ids[(u[ids] + v[ids]) != 0]
                        for i in sorted(set([ids[0], *acted[:1]])):
                            actions, m = replay(
                                selector, k, a["level"][i], int(a["key"][i]), c, split == "ood"
                            )
                            expected = [selector.bank[u[i]], selector.bank[v[i]]]
                            if list(actions.values()) != expected:
                                raise ValueError((split, i, actions, expected))
                            np.testing.assert_array_equal(m, b["full"][j[i], v[i]])
                            rows.append(
                                dict(
                                    split=split,
                                    arm=arm,
                                    seed=seed,
                                    controller=base,
                                    kind=k,
                                    key=a["key"][i],
                                    first=ACTIONS[actions[85]],
                                    second=ACTIONS[actions[105]],
                                    success=m[0],
                                    survival=m[1],
                                    utility=m[4],
                                )
                            )
    table(OUT / "replay_check.csv", rows)


if __name__ == "__main__":
    verify()
