import math

import torch
from torch import nn


def gae(r, v, next_v, fall, timeout, gamma=0.99, lam=0.95):
    adv = torch.empty_like(r)
    carry = 0.0
    for i in reversed(range(len(r))):
        td = r[i] + gamma * next_v[i] * (~fall[i]) - v[i]
        carry = td + gamma * lam * carry * ~(fall[i] | timeout[i])
        adv[i] = carry
    return adv, adv + v


def logprob(mu, std, z):
    log_jac = 2 * (math.log(2) - z - nn.functional.softplus(-2 * z))
    return (
        -0.5 * ((z - mu) / std).square() - std.log() - 0.5 * math.log(2 * math.pi) - log_jac
    ).sum(-1)


def clipped(ratio, adv):
    return -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()


class PPO(nn.Module):
    def __init__(self):
        super().__init__()

        def net(n):
            return nn.Sequential(
                nn.Linear(69, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(), nn.Linear(128, n)
            )

        self.actor = net(12)
        self.critic = net(1)
        nn.init.orthogonal_(self.actor[-1].weight, 0.01)
        nn.init.zeros_(self.actor[-1].bias)
        self.logstd = nn.Parameter(torch.full((12,), -1.6))
        self.register_buffer("mean", torch.zeros(69))
        self.register_buffer("var", torch.ones(69))

    def norm(self, x):
        return ((x - self.mean) * self.var.clamp_min(0.01).rsqrt()).clamp(-5, 5)

    def policy(self, x):
        return self.actor(self.norm(x)).tanh()

    @torch.no_grad()
    def collect(self, e, h):
        b = torch.empty(h, e.n, 69 + 12 + 5, device=e.device)
        flags = torch.empty(h, e.n, 3, device=e.device, dtype=torch.bool)
        stats = []
        for i in range(h):
            x = e.observe()
            a = self.norm(x)
            mu, std = self.actor(a), self.logstd.exp()
            z = mu + torch.randn_like(mu) * std
            r, f, t = e.step(z.tanh())
            v = self.critic(a)
            nv = self.critic(self.norm(e.observe()))
            b[i] = torch.cat(
                (x, z, logprob(mu, std, z)[:, None], v, nv, r[:, None], e.age[:, None]), 1
            )
            flags[i] = torch.stack((f, t, e.success), 1)
            stats.append(torch.cat((e.parts.mean(0), e.error.mean()[None])))
            e.adapt(f | t)
            e.reset(f | t)
        return b, flags, torch.stack(stats).mean(0)

    def update(self, b, flags, opt, mb=2048):
        f, t, s = flags.unbind(-1)
        lp, v, nv, r, length = b[:, :, 81:].unbind(-1)
        adv, ret = gae(r, v, nv, f, t)
        a = (adv.flatten() - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        x = b[:, :, :69].flatten(0, 1)
        obs = self.norm(x)
        z = b[:, :, 69:81].flatten(0, 1)
        metrics = []
        for _ in range(4):
            for j in torch.randperm(len(a), device=x.device).split(mb):
                mu, std = self.actor(obs[j]), self.logstd.exp()
                diff = logprob(mu, std, z[j]) - lp.flatten()[j]
                ratio = diff.exp()
                kl = (ratio - 1 - diff).mean()
                actor = clipped(ratio, a[j])
                value = (self.critic(obs[j]).squeeze(-1) - ret.flatten()[j]).square().mean()
                entropy = (self.logstd + 0.5 * math.log(2 * math.pi * math.e)).sum()
                opt.zero_grad(set_to_none=True)
                (actor + 0.5 * value - 0.001 * entropy).backward()
                norm = nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    self.logstd.clamp_(-3, -0.5)
                    metrics.append(
                        torch.stack(
                            (
                                actor,
                                value,
                                entropy,
                                kl,
                                norm,
                                ((ratio - 1).abs() > 0.2).float().mean(),
                            )
                        )
                    )
            if float(kl.detach()) > 0.035:
                break
        with torch.no_grad():
            self.mean.lerp_(x.mean(0), 0.01)
            self.var.lerp_(x.var(0, unbiased=False), 0.01)
            count = (f | t).sum()
            out = torch.cat(
                (
                    torch.stack(metrics).mean(0),
                    torch.stack(
                        (
                            1 - (ret - v).var() / (ret.var() + 1e-8),
                            r.mean(),
                            count,
                            f.sum(),
                            s.sum(),
                            (length * (f | t)).sum(),
                            z.tanh().std(),
                            (z.tanh().abs() > 0.95).float().mean(),
                        )
                    ),
                )
            )
            if not torch.isfinite(out).all():
                raise FloatingPointError("Non-finite PPO statistics")
            return dict(
                zip(
                    "actor_loss critic_loss latent_entropy kl grad_norm clip_fraction explained_variance reward episodes falls recoveries length_sum action_std saturation".split(),
                    out.tolist(),
                )
            )
