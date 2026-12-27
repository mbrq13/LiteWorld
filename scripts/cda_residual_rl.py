"""One-decision residual policy gradient for the capped early-force pilot."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from liteworld.cc.sim import _HOME, _PULSE

PROBE, SHORT, END = 82, 145, 205
SEEDS = (11, 29, 47)
SIGMA = 1.0
BATCH = 8
EPOCHS = 2


def offset(z):
    """Bound the joint target to the convex hull of four fixed joint pulses."""
    if np.shape(z) != (2,) or not np.isfinite(z).all():
        raise ValueError("Expected a finite two-dimensional latent action")
    hip, extension = z / (1 + np.abs(z).sum())
    return np.tile([0.15 * hip, -0.10 * extension, 0.20 * extension], 4).astype(np.float32)


def score_gradient(features, eps, plus, minus):
    """REINFORCE ascent direction for two antithetic Gaussian draws."""
    return np.outer(features, eps) * (plus - minus) / (2 * SIGMA)


class ResidualPulse:
    """Mixin for ClippedSim. Sim.run handles expiry and the original actor memory."""

    def apply(self, delta):
        t = self._trial
        if t.tick != PROBE or t.until > t.tick or t.count or t.fall >= 0:
            raise ValueError("Expected a live first probe")
        if delta.shape != (12,) or not np.isfinite(delta).all():
            raise ValueError("Invalid residual")
        if (
            abs(delta[0]) / 0.15 + abs(delta[2]) / 0.20 > 1.000001
            or delta[1] != -0.5 * delta[2]
            or not np.array_equal(delta, np.tile(delta[:3], 4))
        ):
            raise ValueError("Residual outside the fixed joint-pulse hull")
        if np.any(delta):
            t.maneuver, t.until = "continuous", t.tick + _PULSE
            t.count += 1
            t.offset = delta.copy()

    def _step(self, target):
        t = self._trial
        if t.maneuver == "continuous":
            t.last = t.last + 4 * t.offset
            target = _HOME + 0.25 * t.last
        super()._step(target)


class Policy:
    """Linear Gaussian mean with an explicit zero initial residual."""

    def __init__(self, histories):
        self.mean = histories.mean(axis=(0, 1))
        self.scale = histories.std(axis=(0, 1)).clip(0.03)
        self.weights = np.zeros((91, 2))

    def features(self, x):
        x = (np.asarray(x) - self.mean) / self.scale
        if x.shape != (10, 45) or not np.isfinite(x).all():
            raise ValueError("Expected a finite decision history")
        bins = x.clip(-6, 6).reshape(2, 5, 45).mean(axis=1)
        return np.append(bins.ravel() / np.sqrt(90), 1.0)

    def mean_action(self, x):
        return self.features(x) @ self.weights

    def score(self, x):
        return float(np.abs(offset(self.mean_action(x))).max())


def schedule(split, controllers):
    if split not in (115, 116):
        raise ValueError("Only early-force development keys are allowed")
    for family, count, start in (("force", 48, 0), ("sham", 32, 10000)):
        for i in range(count):
            key = split * 1_000_000 + start + i
            level = (170, 185, 200)[i % 3] if family == "force" else 0
            for controller in controllers:
                yield controller, family, level, key


def prefix(sim, setup, family, level, key):
    setup(sim, family, level, key, "development")
    sim.run(PROBE)
    return sim.history(), sim.metrics()["fall"] >= 0


def rollout(sim, state, delta=None):
    sim.restore(state)
    if delta is not None:
        sim.apply(delta)
    sim.run(SHORT)
    sim.run(END)
    return dict(sim.metrics(), progress_m=float(sim.data.qpos[0]))


def train(sims, setup, output, persist):
    live, sham = [], []
    steps = 0
    for c, family, level, key in schedule(115, sims):
        sim = sims[c]
        x, early = prefix(sim, setup, family, level, key)
        steps += 10 * PROBE
        if family == "sham":
            sham.append(x)
        elif early:
            sim.run(END)
            steps += 10 * (END - PROBE)
        else:
            live.append((c, key, x, sim.snapshot()))
    if not live:
        raise ValueError("No live force training rows")
    histories = np.stack([row[2] for row in live])
    fits, logs = {}, []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        model = Policy(histories)
        updates = informative = 0
        for epoch in range(EPOCHS):
            order = rng.permutation(len(live))
            for start in range(0, len(order), BATCH):
                batch = order[start : start + BATCH]
                gradient = np.zeros_like(model.weights)
                for i in batch:
                    c, key, x, state = live[i]
                    features = model.features(x)
                    mu = features @ model.weights
                    eps = rng.standard_normal(2)
                    rewards = []
                    for sign in (1, -1):
                        delta = offset(mu + sign * SIGMA * eps)
                        result = rollout(sims[c], state, delta)
                        steps += 10 * (END - PROBE)
                        rewards.append(result["success"])
                        logs.append(
                            dict(
                                seed=seed,
                                epoch=epoch,
                                key=key,
                                controller=c,
                                sign=sign,
                                offset_rad=delta[:3].tolist(),
                                success=rewards[-1],
                            )
                        )
                    informative += int(rewards[0] != rewards[1])
                    gradient += score_gradient(features, eps, *rewards)
                model.weights += gradient / len(batch)
                updates += 1
                persist(output / "progress.json", {"count": len(logs), "phase": "training"})
        cutoff = max(
            float(np.quantile([model.score(x) for x in histories], 0.70, method="higher")),
            max(model.score(x) for x in sham),
        )
        fits[seed] = (model, cutoff)
        np.savez(
            output / f"policy-{seed}.npz",
            mean=model.mean,
            scale=model.scale,
            weights=model.weights,
            cutoff=cutoff,
            updates=updates,
            informative=informative,
        )
    persist(output / "exploration.json", logs)
    return fits, steps, len(logs)


def evaluate(sims, setup, fits, output, persist, samples):
    from liteworld.campaign.pilot import effects, nominal_effect, split_records
    from liteworld.campaign.screen import table

    records = {name: {s: [] for s in SEEDS} for name in ("frozen", "residual")}
    steps, checks, rows = 0, set(), []
    for count, (c, family, level, key) in enumerate(schedule(116, sims), start=1):
        sim = sims[c]
        x, early = prefix(sim, setup, family, level, key)
        state = sim.snapshot()
        base = rollout(sim, state)
        steps += 10 * END
        if (c, family) not in checks:
            setup(sim, family, level, key, "development")
            sim.run(END)
            steps += 10 * END
            if any(base[k] != v for k, v in sim.metrics().items()):
                raise RuntimeError("Frozen branch differs from uninterrupted rollout")
            checks.add((c, family))
        for seed, (model, cutoff) in fits.items():
            take = not early and model.score(x) > cutoff
            delta = offset(model.mean_action(x)) if take else np.zeros(12)
            result = rollout(sim, state, delta) if take else base
            steps += int(take) * 10 * (END - PROBE)
            for arm, outcome in (("frozen", base), ("residual", result)):
                acted = arm == "residual" and take
                row = dict(
                    key=key,
                    controller=c,
                    family=family,
                    level=level,
                    early=int(early),
                    history_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                    action=int(acted),
                    hip_rad=float(delta[0]) if acted else 0.0,
                    calf_rad=float(delta[2]) if acted else 0.0,
                    utility=outcome["return"],
                    uncharged=outcome["return"] + 0.02 * acted,
                    **outcome,
                )
                records[arm][seed].append(row)
                rows.append(dict(arm=arm, seed=seed, **row))
        persist(output / "progress.json", {"phase": "validation", "count": samples + count})
    table(output / "decisions.csv", rows)
    arm, base = (split_records(records[k]) for k in ("residual", "frozen"))
    return {
        "validation_steps": steps,
        "force": {m: effects(arm, base, m) for m in ("success", "utility", "uncharged")},
        "nominal": nominal_effect(
            split_records(records["residual"], True), split_records(records["frozen"], True)
        ),
        "applied": {
            family: {
                str(s): sum(r["action"] for r in group if r["family"] == family)
                for s, group in records["residual"].items()
            }
            for family in ("force", "sham")
        },
    }


def pilot(output):
    import liteworld.campaign.early_force as early_force
    import liteworld.campaign.physics as physics
    import liteworld.campaign.screen as screen
    from liteworld.campaign.watchdog import persist

    if (
        early_force.TRAIN,
        early_force.VALID,
        early_force.PROBE,
        screen.SHORT,
        screen.END,
        early_force.LEVELS,
        early_force.SEEDS,
        screen.CONTROLLERS,
        _PULSE,
    ) != (115, 116, PROBE, SHORT, END, (170, 185, 200), SEEDS, ("cts", "moe"), 15):
        raise RuntimeError("Early-force design changed")

    class Simulator(ResidualPulse, physics.ClippedSim):
        pass

    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    sims = {c: Simulator(c) for c in screen.CONTROLLERS}
    fits, steps, samples = train(sims, screen.setup, output, persist)
    summary = evaluate(sims, screen.setup, fits, output, persist, samples)
    summary.update(
        training_steps=steps, exploration_actions=samples, seconds=time.monotonic() - start
    )
    persist(output / "summary.json", summary)


def check():
    """No simulator assets, training, data reads or policy updates."""
    from unittest.mock import patch

    from liteworld.cc.sim import Sim, _Trial

    class Stub(Sim):
        def __init__(self):
            self._trial = _Trial("sham", 0, 0.5, 70, 0, tick=PROBE)
            self.controller, self._other = "cts", "moe"
            self._actors = dict.fromkeys(("cts", "moe"), lambda x: torch.ones(1, 12))
            self.model = self.data = None
            self.trace = []

        def _input(self):
            return np.append(np.zeros(33, dtype=np.float32), self._trial.last), None

        def _step(self, target):
            self.trace.append((target, self._trial.frames[-1][33:]))

    class Fake(ResidualPulse, Stub):
        pass

    x = np.ones((10, 45), dtype=np.float32)
    model = Policy(x[None])
    assert model.score(x) == 0
    phi = model.features(x)
    eps = np.array([1.0, -2.0])
    assert not score_gradient(phi, eps, 1, 1).any()
    np.testing.assert_array_equal(score_gradient(phi, eps, 1, 0)[-1], eps / (2 * SIGMA))
    np.testing.assert_array_equal(score_gradient(phi, eps, 0, 1)[-1], -eps / (2 * SIGMA))
    d = offset(np.array([2.0, -3.0]))
    np.testing.assert_allclose(d, np.tile([0.05, 0.05, -0.10], 4))
    for delta in (offset(model.mean_action(x)), d):
        sim = Fake()
        sim.apply(delta)
        with patch("liteworld.cc.sim.mj.mj_forward"):
            sim.run(PROBE + 17)
        assert sim._trial.count == int(np.any(delta))
        for i, (target, previous) in enumerate(sim.trace):
            expected = _HOME + 0.25 + (delta if i < 15 else 0)
            np.testing.assert_allclose(target, expected, atol=2e-7)
            prev = 1 + 4 * delta if 0 < i <= 15 else float(i > 0)
            np.testing.assert_allclose(previous, prev)
    train_keys, validation_keys = [
        {k for _, _, _, k in schedule(split, ("cts", "moe"))} for split in (115, 116)
    ]
    assert len(train_keys) == len(validation_keys) == 80 and train_keys.isdisjoint(validation_keys)
    print(
        "Passed synthetic gradient, offset, zero initialization, pulse, memory and schedule checks"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--pilot", type=Path, metavar="NEW_DIRECTORY")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.check:
        check()
    else:
        pilot(args.pilot)
