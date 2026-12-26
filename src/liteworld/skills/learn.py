"""Train matched option policies with shared causal observations and auxiliary labels."""

import json
import time
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from liteworld.cf.train import SEEDS, atomic_save, setup
from liteworld.skills.physical import RUN, write
from liteworld.skills.pool import BANK, BASE, DATA, OUT, SIZES, table
from liteworld.v2.diagnostics import calibrate, calibrated, rates

ARMS = ("uniform", "failure", "viable")


def chosen(d, arm, k):
    y = d["y"]
    if arm == "all":
        return np.arange(6)
    rng = np.random.default_rng([k, 11])
    a = rng.integers(2)
    options = np.delete(np.arange(6), a)
    if arm == "uniform":
        extra = rng.choice(options, 2, replace=False)
    else:
        events = d["events"]
        score = np.array(
            [events[t : t + 6].any() + 2.0 * events[t : t + 6, 1:].any() for t in d["t"]]
        )
        if arm == "viable":
            score = y[:, 0, 1] * y[:, :, 2].max(1) * 10.0 + y[:, :, 0].max(1) - y[:, 0, 0]
        extra = options[np.argsort(-score[options] + rng.random(5) * 1e-5)[:2]]
    return np.r_[a, extra]


def dataset(split, arm="all", n=None):
    rows = []
    for k in range(BASE[split], BASE[split] + (n or SIZES[split])):
        with np.load(DATA / f"{k}.npz") as d:
            idx = chosen(d, arm, k)
            rows.append((d["x"][idx], d["y"][idx]))
    return tuple(torch.tensor(np.concatenate(a), dtype=torch.float32) for a in zip(*rows))


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(153))
        self.register_buffer("std", torch.ones(153))
        self.layers = nn.Sequential(
            nn.Linear(153, 96),
            nn.SiLU(),
            nn.LayerNorm(96),
            nn.Linear(96, 48),
            nn.SiLU(),
            nn.Linear(48, len(BANK) * 4),
        )

    def forward(self, x):
        return self.layers(((x - self.mu) / self.std).clamp(-5, 5)).reshape(-1, len(BANK), 4)


def loss(z, y, mode):
    val = F.smooth_l1_loss(z[:, :, 0], y[:, :, 0])
    labels = F.binary_cross_entropy_with_logits(z[:, :, 1:3], y[:, :, 1:3])
    imitate = F.cross_entropy(z[:, :, 3], y[:, :, 0].argmax(1))
    return val + 0.5 * labels + (imitate if mode == "clone" else 0.0)


def select(z, mode):
    return z[:, :, 3 if mode == "clone" else 0].argmax(1)


def tag(arm, seed, n, mode):
    return f"{arm}_{seed}_{n}_{mode}"


def fit(arm, seed, n, mode, dev):
    name = tag(arm, seed, n, mode)
    p = RUN / (name + ".pt")
    last = RUN / (name + ".last.pt")
    out = OUT / (name + ".json")
    if out.exists() and p.exists():
        return json.loads(out.read_text())
    setup(seed)
    start = time.monotonic()
    x, y = [t.cuda() for t in dataset(0, arm, n)]
    vx, vy = dev
    net = Policy().cuda()
    net.mu.copy_(x.mean(0))
    net.std.copy_(x.std(0).clamp_min(0.04))
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    log = []
    best = 1e9
    if last.exists():
        obj = torch.load(last, map_location="cpu", weights_only=True)
        net.load_state_dict(obj["state"])
        opt.load_state_dict(obj["opt"])
        log, best = obj["log"], obj["best"]
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(len(log) + 1, 41):
        torch.manual_seed(1000 * seed + epoch)
        tic = time.monotonic()
        for j in torch.randperm(len(x), device="cuda").split(48):
            batch_loss = loss(net(x[j]), y[j], mode)
            opt.zero_grad(set_to_none=True)
            batch_loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        torch.cuda.synchronize()
        dt = time.monotonic() - tic
        with torch.inference_mode():
            z = net(vx)
            objective = loss(z, vy, mode).item()
            pick = select(z, mode)
            utility = float(vy[torch.arange(len(vy)), pick, 0].mean())
            log.append(dict(epoch=epoch, loss=objective, utility=utility, seconds=dt))
            if objective < best:
                best = objective
                cal = calibrate(z[:, 0, 1].sigmoid().cpu().numpy(), vy[:, 0, 1].cpu().numpy())
                atomic_save(
                    dict(state=net.state_dict(), epoch=epoch, mode=mode, cal=cal.tolist()), p
                )
        atomic_save(dict(state=net.state_dict(), opt=opt.state_dict(), log=log, best=best), last)
    bestrow = min(log, key=lambda r: r["loss"])
    r = dict(
        name=name,
        params=sum(a.numel() for a in net.parameters()),
        updates=40 * len(x) // 48,
        log=log,
        utility=bestrow["utility"],
        epoch=bestrow["epoch"],
        wall=time.monotonic() - start,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    write(out, r)
    return r


@lru_cache(None)
def weights(name):
    ck = torch.load(RUN / (name + ".pt"), weights_only=True, map_location="cpu")
    net = Policy()
    net.load_state_dict(ck["state"])
    return net.eval(), ck["mode"], np.array(ck["cal"])


@torch.inference_mode()
def policy(name, x):
    net, mode, cal = weights(name)
    z = net(torch.as_tensor(x, dtype=torch.float32))
    pick = select(z, mode)
    idx = torch.arange(len(z))
    uplift = z[idx, pick, 0] - z[:, 0, 0]
    opportunity = z[idx, pick, 2].sigmoid() - z[:, 0, 2].sigmoid()
    gain = uplift + 0.25 * opportunity
    return pick.numpy(), gain.numpy(), calibrated(z[:, 0, 1].sigmoid().numpy(), cal)


def train(stage):
    val = dataset(1)
    dev = tuple(t.cuda() for t in val)
    x, y = val
    hold = float(y[:, 0, 0].mean())
    random = float(y[:, :, 0].mean())
    if stage == "pilot":
        means = {
            m: float(np.mean([fit("viable", s, 32, m, dev)["utility"] for s in SEEDS]))
            for m in ("clone", "value")
        }
        mode = max(means, key=means.get)
        r = dict(
            means=means, mode=mode, hold=hold, random=random, go=means[mode] > min(hold, random)
        )
        write(OUT / "pilot_choice.json", r)
        print(r, flush=True)
        return
    choice = json.loads((OUT / "pilot_choice.json").read_text())
    assert choice["go"]
    mode = choice["mode"]
    scores = {v: [] for v in (0.05, 0.15, 0.30)}
    for n in (32, 160):
        for arm in ARMS:
            for seed in SEEDS:
                info = fit(arm, seed, n, mode, dev)
                if arm == "viable" and n == 160:
                    pick, gain, risk = policy(info["name"], x)
                    for v in scores:
                        scores[v].append(
                            float(y[np.arange(len(y)), np.where(gain >= v, pick, 0), 0].mean())
                        )
    means = {v: np.mean(a) for v, a in scores.items()}
    write(
        OUT / "selection.json", dict(mode=mode, threshold=max(means, key=means.get), scores=means)
    )


def test():
    mode = json.loads((OUT / "selection.json").read_text())["mode"]
    x, y = dataset(2)
    y = y.numpy()
    rows = []
    for arm in ARMS:
        for n in (32, 160):
            for seed in SEEDS:
                p, g, r = policy(tag(arm, seed, n, mode), x)
                z = y[np.arange(len(p)), p]
                rows.append(
                    dict(
                        arm=arm,
                        sources=n,
                        seed=seed,
                        utility=z[:, 0].mean(),
                        recover=z[:, 2].mean(),
                        hold=y[:, 0, 0].mean(),
                        oracle=y[:, :, 0].max(1).mean(),
                        agreement=(p == y[:, :, 0].argmax(1)).mean(),
                        **rates(r, y[:, 0, 1], 0.25),
                    )
                )
    table(OUT / "predict.csv", rows)
