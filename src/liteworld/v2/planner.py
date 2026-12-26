"""CEM in command space. Only sensor data, previous commands and route odometry enter here."""

import numpy as np
import torch

from liteworld.controllers.base import LIMIT
from liteworld.v2.course import FAR, rays
from liteworld.v2.data import CFG
from liteworld.v2.model import optics


def points(image, state, vertical=True):
    """Back-project the high portion of an obstacle in the current body frame."""
    res = len(image)
    dirs, norm = rays(res)
    v = dirs.reshape(res, res, 3)[res // 8 : res // 2 : 3]
    dist = (
        norm.reshape(res, res)[res // 8 : res // 2 : 3]
        * image[res // 8 : res // 2 : 3]
        * FAR
        / 255.0
    )
    x, y, z = (v * dist[:, :, None]).transpose(2, 0, 1)
    forward = 0.31 + 0.37460659 * y - 0.92718385 * z
    left = -x
    up = 0.045 + 0.92718385 * y + 0.37460659 * z
    gx, gy = state[3:5]
    height = state[7] - gx * forward - gy * left + np.sqrt(max(0, 1 - gx * gx - gy * gy)) * up
    mask = (
        (image[res // 8 : res // 2 : 3] < 250) & (height > 0.26 + 0.035 * forward) & (forward < 2.8)
    )
    if vertical:
        # A vertical obstacle face has similar forward depth over adjacent elevations.
        # A ramp recedes in the image. Reject pixels without vertical support.
        adjacent = (np.abs(np.diff(forward, axis=0)) < 0.055) & (
            np.abs(np.diff(height, axis=0)) > 0.012
        )
        mask &= np.pad(adjacent, ((1, 0), (0, 0))) | np.pad(adjacent, ((0, 1), (0, 0)))
    if mask.sum() < 4:
        return None
    return np.array([np.quantile(forward[mask], 0.1), left[mask].min(), left[mask].max()])


class Tracker:
    """One short-lived obstacle segment, updated by odometry through the camera blind zone."""

    def __init__(self, vertical=True):
        self.vertical = vertical
        self.obstacle = None
        self.age = 0

    def update(self, image, state):
        p = points(image, state, self.vertical)
        if self.obstacle is not None:
            self.obstacle[0] -= 0.1 * state[0]
            self.obstacle[1:] -= 0.1 * (state[1] + state[2] * self.obstacle[0])
            self.age += 1
            if self.obstacle[0] < -0.45 or self.age > 13:
                self.obstacle = None
        if p is not None:
            if self.obstacle is not None and abs(p[0] - self.obstacle[0]) < 0.35:
                p[1] = min(p[1], self.obstacle[1])
                p[2] = max(p[2], self.obstacle[2])
            self.obstacle = p
            self.age = 0
        return self.obstacle


def guide(ref, pose, obstacle):
    _, y, yaw = pose
    lateral = np.clip(-0.65 * y - 0.7 * yaw, -0.4, 0.4)
    speed = ref[0]
    if obstacle is not None:
        x, left, right = obstacle
        if -0.35 < x < 2.35 and left < 0.36 and right > -0.36:
            margin = left - 0.45 if abs(left) < abs(right) else right + 0.45
            lateral = np.clip(margin / max(0.45, (x - 0.35) / speed), -0.62, 0.62)
            speed = max(ref[0] - 0.31, ref[0] - 0.3 * abs(lateral))
    return np.array([speed, lateral, np.clip(-1.1 * yaw, -0.48, 0.48)])


def route(pred, pose):
    theta = torch.cumsum(0.1 * pred[:, :, 2], 1)
    x = torch.cumsum(0.1 * (pred[:, :, 0] * theta.cos() - pred[:, :, 1] * theta.sin()), 1)
    y = torch.cumsum(0.1 * (pred[:, :, 1] * theta.cos() + pred[:, :, 0] * theta.sin()), 1)
    global_y = pose[1] + x * np.sin(pose[2]) + y * np.cos(pose[2])
    progress = x * np.cos(pose[2]) - y * np.sin(pose[2])
    return x, y, theta, global_y, progress


def barrier_cost(x, y, obstacle):
    if obstacle is None:
        return 0.0
    distance, lo, hi = obstacle
    # A soft footprint and short continuation of predicted lateral travel.
    center = (lo + hi) / 2
    radius = (hi - lo) / 2 + 0.34
    dx = (distance - x).abs()
    violation = torch.relu(radius - (y - center).abs())
    danger = (violation.square() * torch.sigmoid((0.64 - dx) * 9)).amax(1)
    extra = torch.clamp((distance - 0.32 - x[:, -1]) / 0.8, 0, 1.4)
    terminal = y[:, -1] * (1 + extra)
    return 6 * danger + 2.2 * torch.relu(radius - (terminal - center).abs()).square() * np.clip(
        (2.45 - distance), 0, 1
    )


def tail_cost(prob, alpha=0.8):
    """Exact upper-tail CVaR for unit-loss Bernoulli events, marginally."""
    return torch.clamp(prob / (1 - alpha), max=1.0)


class Planner:
    def __init__(self, net, params, method, seed, weight=1.0, tail=0.25):
        self.net = net
        self.params = torch.tensor(params, dtype=torch.float32)
        self.method = method
        self.weight = weight
        self.tail = tail
        self.gen = torch.Generator().manual_seed(seed)
        self.last = torch.zeros(3)
        self.mean = torch.zeros(CFG["horizon"], 3)
        self.limit = torch.from_numpy(LIMIT)
        self.radius = torch.tensor([0.36, 0.65, 0.54])
        self.noise = torch.tensor([0.16, 0.32, 0.22])
        self.importance = torch.tensor([1.0, 0.55, 0.32])

    def risk(self, logits):
        p = self.net.risk(logits)[:, -1].clamp(1e-6, 1 - 1e-6)
        return torch.sigmoid(torch.logit(p) * self.params[0] + self.params[1])

    @torch.inference_mode()
    def plan(self, history, depth, ref, pose, obstacle):
        net = self.net
        h = torch.from_numpy(history)[None]
        d = None
        if net.spec["vision"]:
            d = optics(torch.from_numpy(depth[[0, (len(depth) - 1) // 2, -1]]))[None]
        z = net.encode(h, d)[0]
        start = h[:, -1, :9]
        n, H = CFG["candidates"], CFG["horizon"]
        target = torch.as_tensor(ref, dtype=torch.float32)
        mean, std = self.mean, self.noise
        guarded = self.method in ("V2-V", "V2-R", "Guard")
        use_risk = self.method in ("V2-R", "RiskOnly")
        prior = guide(ref, pose, obstacle if guarded else None)
        for j in range(CFG["iterations"]):
            noise = torch.randn((n, H + 1, 3), generator=self.gen)
            delta = mean + std * (0.9 * noise[:, :1] + 0.42 * noise[:, 1:])
            delta[0] = 0
            delta[1] = mean
            delta[2] = torch.tensor(prior) - target
            delta[3:5] = 0
            delta[3, :, 1] = 0.61
            delta[4, :, 1] = -0.61
            u = (target + delta.clamp(-self.radius, self.radius)).clamp(-self.limit, self.limit)
            pred, logits, _ = net.rollout(start, z, u)
            x, y, theta, global_y, progress = route(pred, pose)
            # Lateral motion is a valid detour. Progress and time have independent costs.
            score = ((pred[:, :, :3] - target).square() * self.importance).sum(-1)
            score += 1.5 * pred[:, :, 3:5].square().sum(-1) + 0.01 * pred[:, :, 5:7].square().sum(
                -1
            )
            score += 9 * torch.relu(0.29 - pred[:, :, 7]).square()
            du = u - torch.cat((self.last.expand(n, 1, 3), u[:, :-1]), 1)
            score += 0.07 * (u - target).square().sum(-1) + 0.08 * du.square().sum(-1)
            cost = score.mean(1) - 0.22 * progress[:, -1] + 0.24 * (pose[2] + theta[:, -1]).square()
            cost += (0.055 if guarded and obstacle is not None else 0.32) * global_y[:, -1].square()
            if guarded:
                cost += barrier_cost(x, y, obstacle)
            if use_risk:
                risk = self.risk(logits)
                # Expected severity, tail exposure and Bernoulli predictive deviation.
                robust = (
                    (1 - self.tail) * risk
                    + self.tail * tail_cost(risk)
                    + 0.07 * (risk * (1 - risk)).sqrt()
                )
                cost += self.weight * (
                    0.18 * robust[:, 0] + 1.25 * robust[:, 1] + 0.95 * robust[:, 2]
                )
            # Keep the elites in a single detour direction at a symmetric fork.
            if guarded and obstacle is not None and obstacle[1] < 0.30 and obstacle[2] > -0.30:
                winner = u[cost.argmin(), :, 1].mean()
                cost += 0.6 * (winner * u[:, :, 1].mean(1) < 0)
            elite = u[cost.topk(6, largest=False).indices] - target
            mean = elite.mean(0)
            std = elite.std(0, unbiased=False).clamp_min(0.03)
        self.mean = torch.cat((mean[1:], mean[-1:])) * 0.9
        chosen = (target + mean).clamp(-self.limit, self.limit)
        self.last = chosen[0]
        pred, logits, _ = net.rollout(start, z, chosen[None])
        x, y, _, _, _ = route(pred, pose)
        return self.last.numpy(), self.risk(logits)[0].numpy(), torch.stack((x, y), -1)[0].numpy()
