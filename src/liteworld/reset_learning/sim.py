"""Matched Go2 continuations from dynamically reached controller states."""

from dataclasses import asdict, dataclass

import numpy as np

from liteworld.campaign.physics import ClippedSim

END = 205
DURATIONS = (0, 15, 30, 45)
POLICIES = ("cts", "moe")


@dataclass(frozen=True)
class Scenario:
    key: int
    speed: float
    onset: int
    start: int
    joints: tuple
    loss: float
    restore_at: int
    restored: float
    shape: str
    push: tuple
    switched: bool = False


def scenario(key, distribution):
    rng = np.random.default_rng(key)
    speed = rng.uniform(*((0.90, 1.05) if distribution == "ood" else (0.45, 0.90)))
    onset = int(rng.integers(55, 86))
    start = onset + int(rng.integers(5, 13))
    pattern = key % 3
    leg = int(rng.integers(4))
    joints = (
        tuple(range(12))
        if pattern == 0
        else tuple(range(3 * leg, 3 * leg + 3))
        if pattern == 1
        else (int(rng.integers(12)),)
    )
    loss = float(rng.uniform(0.1, 0.85)) if distribution != "nominal" else 0.0
    family = (key // 3) % 3
    restored = (0.0, float(rng.uniform(0.15, 0.85)), 1.0)[family]
    shape = ("abrupt", "gradual", "nonmonotone")[(key // 9) % 3]
    restore_at = onset + int(rng.integers(18, 59))
    switched = distribution in ("switch", "ood-switch", "nominal-switch")
    if distribution in ("stress", "ood-stress", "switch", "ood-switch"):
        speed = rng.uniform(*((0.90, 1.05) if distribution.startswith("ood") else (0.45, 0.90)))
        loss = float(rng.uniform(0.50, 0.70))
        if pattern == 2:
            # Two adjacent legs share a simulated power loss.
            other = leg ^ 1
            joints = tuple(range(3 * leg, 3 * leg + 3)) + tuple(range(3 * other, 3 * other + 3))
        else:
            joints = tuple(range(12))
        restored = (0.0, 0.35, 0.8)[family]
        restore_at = onset + int(rng.integers(30, 74))
    if distribution == "nominal-switch":
        loss = 0.0
    azimuth = rng.uniform(0, np.pi * 2)
    amplitude = rng.uniform(35, 75) if distribution.startswith("ood") else 0.0
    push = tuple(amplitude * np.array([np.cos(azimuth), np.sin(azimuth)]))
    return Scenario(
        key, float(speed), onset, start, joints, loss, restore_at, restored, shape, push, switched
    )


def residual_loss(spec, tick):
    if tick < spec.onset:
        return 0.0
    age = tick - spec.restore_at
    if age < 0 or not spec.restored:
        return spec.loss
    if spec.shape == "abrupt":
        fraction = 1.0
    elif spec.shape == "gradual":
        fraction = min(1.0, age / 16.0)
    else:
        fraction = np.interp(age, (0, 5, 11, 18), (0, 0.75, 0.30, 1))
    return spec.loss * (1 - spec.restored * fraction)


class ResetSim(ClippedSim):
    def configure(self, spec):
        self.reset("sham", 0, spec.key)
        self._trial.scenario = spec
        self._trial.speed = spec.speed
        self._trial.intervention_ticks = 0
        self._trial.saturated_ticks = 0
        self._trial.tracking_square_sum = 0.0
        self._trial.recovery_streak = 0
        self._trial.recovery_tick = -1

    def arm(self, duration, action="boost"):
        t = self._trial
        if t.maneuver != "noop" or duration not in DURATIONS:
            raise ValueError("Unsupported intervention")
        if duration and t.fall < 0:
            t.count += 1
            t.maneuver = action
            t.until = t.tick + duration

    def release(self):
        self._trial.maneuver = "noop"
        self._trial.until = self._trial.tick

    def _step(self, target):
        t = self._trial
        spec = t.scenario
        gain = self.model.actuator_gainprm[:, 0]
        gain[list(spec.joints)] = 1 - residual_loss(spec, t.tick)
        self.data.xfrc_applied[self._base, :2] = (
            spec.push if spec.onset + 4 <= t.tick < spec.onset + 14 else (0.0, 0.0)
        )
        t.intervention_ticks += int(t.fall < 0 and t.maneuver != "noop")
        super()._step(target)
        t.saturated_ticks += int(
            (np.abs(self.data.ctrl) >= self.model.actuator_ctrlrange[:, 1]).any()
        )
        err, yaw, up, _ = t.tail[-1]
        t.tracking_square_sum += err**2
        if t.tick >= spec.onset:
            t.recovery_streak = (
                t.recovery_streak + 1
                if (t.fall < 0 and err <= 0.35 and yaw <= 0.6 and up >= 0.85)
                else 0
            )
            if t.recovery_streak == 10 and t.recovery_tick < 0:
                t.recovery_tick = t.tick

    def outcome(self):
        t = self._trial
        return {
            **self.metrics(),
            "onset": t.scenario.onset,
            "intervention_ticks": t.intervention_ticks,
            "saturated_ticks": t.saturated_ticks,
            "tracking_rmse": (t.tracking_square_sum / max(1, t.tick)) ** 0.5,
            "recovery_tick": t.recovery_tick,
            "progress_m": float(self.data.qpos[0]),
        }

    def contacts(self):
        return [
            (int(contact.geom1), int(contact.geom2), float(contact.dist))
            for contact in self.data.contact
        ]


def matched(sim, spec, save=None):
    """Produce the four fixed branches with one shared active prefix."""
    sim.configure(spec)
    sim.run(spec.start)
    start = sim.snapshot()
    histories = [sim.history()]
    eligible = [start.trial.fall < 0]
    if save:
        save("start", start, sim.contacts())
    sim.arm(45)
    for stage in (15, 30):
        sim.run(spec.start + stage)
        histories.append(sim.history())
        eligible.append(sim._trial.fall < 0)
        snap = sim.snapshot()
        if save:
            save(str(stage), snap, sim.contacts())
        if stage == 15:
            short = snap
            if spec.switched and sim._trial.maneuver != "noop":
                sim._trial.maneuver = "stance"
        else:
            mid = snap
    sim.run(END)
    outcomes = {45: sim.outcome()}
    branches = END
    for duration, snap in ((0, start), (15, short), (30, mid)):
        sim.restore(snap)
        sim.release()
        sim.run(END)
        outcomes[duration] = sim.outcome()
        branches += END - spec.start - duration
    return {
        "key": spec.key,
        "policy": sim.controller,
        "scenario": asdict(spec),
        "history": np.asarray(histories).tolist(),
        "eligible": eligible,
        "outcomes": [outcomes[d] for d in DURATIONS],
        "physical_steps": 10 * branches,
    }
