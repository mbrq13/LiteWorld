import torch

from liteworld.cc.sim import _EXPORTS, _HOME, _asset

from .physics import Native, Warp


def frozen(name, device):
    a = torch.jit.load(str(_asset("models/go2/" + _EXPORTS[name])), map_location=device).eval()
    for param in a.parameters():
        param.requires_grad_(False)
    return a


def infer(actor, x, h, moe):
    z = actor.normalizer(x)
    h = torch.cat((h[:, 1:], z[:, None]), 1)
    if moe:
        latent, _ = actor.student_moe_encoder(
            h.flatten(1), h[:, :, actor.obs_no_goal_mask].flatten(1)
        )
    else:
        latent = actor.student_encoder(h.flatten(1))
    return actor.actor(torch.cat((latent, z), 1)), h


def weights(rate):
    return 0.04 + (rate * (1 - rate)).clamp_min(0).sqrt()


class Env:
    def __init__(self, n, backend="warp", name="cts", mode="uniform", reward="hybrid"):
        self.p = p = (Warp if backend == "warp" else Native)(n)
        self.device = d = p.device
        self.n = n
        self.mode, self.reward = mode, reward
        self.actor = frozen(name, d)
        self.moe = name == "moe"
        self.home = torch.tensor(_HOME, device=d)
        self.h = torch.zeros(n, 5, 45, device=d)
        self.last = torch.zeros(n, 12, device=d)
        self.delta = self.last.clone()
        self.age = torch.zeros(n, device=d, dtype=torch.long)
        self.speed = torch.linspace(0.45, 0.85, n, device=d)
        self.groups = torch.arange(5, device=d)
        self.rate = torch.full((5,), 0.5, device=d)
        self.group = self.age.clone()
        self.level = torch.tensor(0.5, device=d)
        self.sign = torch.ones_like(self.speed)
        self.rows = torch.arange(n, device=d)
        self.joints = torch.arange(12, device=d)
        self.leg = self.rows % 4
        self.onset = self.age + 45
        self.tail = torch.zeros(n, 25, 3, device=d)
        self.fields = [p.q, p.v, p.warm, p.time, self.h, self.last, self.speed]
        self.bank = []
        self.save()
        if mode != "uniform":
            self.group.copy_(self.rows % 5)
            self.sign.copy_((self.rows % 2) * 2 - 1)
            self.onset.fill_(48)
            for i in range(96):
                self.observe()
                self.step(self.delta)
                if i in (39, 58, 74, 95):
                    self.save()
        self.bank = [torch.stack(col) for col in zip(*self.bank)]
        self.reset(self.age >= 0)

    def save(self):
        self.bank.append([x.clone() for x in self.fields])

    def reset(self, mask):
        n, d = self.n, self.device
        u = torch.rand(9, n, device=d)
        ids = (u[0] * len(self.bank[0])).long()
        row = (u[1] * n).long()
        for x, b in zip(self.fields, self.bank):
            x.copy_(torch.where(mask.view(n, *([1] * (x.ndim - 1))), b[ids, row], x))
        self.speed.copy_(torch.where(mask & (ids == 0), 0.45 + 0.4 * u[2], self.speed))
        cdf = (weights(self.rate) if self.mode == "sgs" else torch.ones_like(self.rate)).cumsum(0)
        g = (u[3, :, None] * cdf[-1] > cdf).sum(1)
        g = torch.where(u[4] < 0.2, (u[5] * 5).long(), g)
        self.group.copy_(torch.where(mask, g, self.group))
        self.onset.copy_(
            torch.where(mask, torch.where(ids == 0, 52, 8) + (u[6] * 20).long(), self.onset)
        )
        self.sign.copy_(torch.where(mask, torch.sign(u[7] - 0.5), self.sign))
        self.leg.copy_(torch.where(mask, (u[8] * 4).long(), self.leg))
        for x in (self.age, self.delta, self.tail):
            x.masked_fill_(mask.view(n, *([1] * (x.ndim - 1))), 0)

    def observe(self):
        q, v = self.p.q.float(), self.p.v.float()
        w, x, y, z = q[:, 3:7].T
        gravity = torch.stack(
            (2 * (w * y - z * x), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)), 1
        )
        cmd = torch.zeros_like(gravity)
        cmd[:, 0] = 2 * self.speed
        obs = torch.cat(
            (0.25 * v[:, 3:6], gravity, cmd, q[:, 7:] - self.home, 0.05 * v[:, 6:], self.last), 1
        )
        self.base, self.next_h = infer(self.actor, obs, self.h, self.moe)
        return torch.cat((obs, self.base, self.delta), 1).clamp(-10, 10)

    def step(self, delta):
        p = self.p
        self.h.copy_(self.next_h)
        change = (delta - self.delta).square().mean(1)
        self.delta.copy_(delta)
        self.last.copy_(self.base + 0.4 * delta)
        t = self.age - self.onset
        g = self.group
        active = (t >= 0) & (t < 42)
        loss = active * (0.30 + 0.29 * self.level)
        leg = self.joints[None, :] // 3 == self.leg[:, None]
        gain = 1 - loss[:, None] * (((g == 2) | (g == 4))[:, None] | ((g == 3)[:, None] & leg))
        push = torch.zeros_like(p.v[:, :2], dtype=torch.float32)
        push[:, 1] = self.sign * ((g == 1) | (g == 4)) * (t >= 0) * (t < 8) * (28 + 36 * self.level)
        self.gain, self.push = gain, push
        p.advance(self.home + 0.25 * self.last, gain, push)
        self.age.add_(1)
        q, v = p.q.float(), p.v.float()
        w, x, y, z = q[:, 3:7].T
        a, b, c = v[:, :3].T
        vx = (1 - 2 * (y * y + z * z)) * a + 2 * (x * y + w * z) * b + 2 * (x * z - w * y) * c
        vy = 2 * (x * y - w * z) * a + (1 - 2 * (x * x + z * z)) * b + 2 * (y * z + w * x) * c
        self.error = ((vx - self.speed).square() + vy.square()).sqrt()
        self.tail = torch.roll(self.tail, -1, 1)
        self.tail[:, -1] = torch.stack((self.error, v[:, 5].abs(), p.low), 1)
        fall = p.low < 0.5
        timeout = (self.age >= 150) & ~fall
        self.success = (
            timeout
            & (self.tail[:, :, 0].mean(1) <= 0.35)
            & (self.tail[:, :, 1].mean(1) <= 0.6)
            & (self.tail[:, :, 2].amin(1) >= 0.85)
        )
        self.parts = torch.stack(
            (
                torch.exp(-5 * self.error.square()),
                -0.6 * (1 - p.low),
                -0.002 * p.work,
                -0.04 * change,
                -0.02 * delta.square().mean(1),
                -8.0 * fall,
                5.0 * self.success,
            ),
            1,
        )
        r = {"dense": self.parts[:, :6], "sparse": self.parts[:, 5:], "hybrid": self.parts}[
            self.reward
        ].sum(1)
        return r, fall, timeout

    def adapt(self, done):
        mask = (self.group[:, None] == self.groups) & done[:, None]
        counts = mask.sum(0)
        rate = (mask & self.success[:, None]).sum(0) / counts.clamp_min(1)
        self.rate.lerp_(rate, 0.12 * (counts > 0))
        self.level.add_(
            0.015
            * ((self.rate.mean() > 0.7).float() - (self.rate.mean() < 0.35).float())
            * done.any()
        ).clamp_(0.1, 1.32)
