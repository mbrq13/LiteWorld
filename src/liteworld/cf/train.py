"""FP32 optimization with epoch checkpoints and validation-only calibration."""

import time

import torch

from liteworld.cf.data import OUT, RUN, H, write
from liteworld.cf.model import Model, conventional, dataset, objective
from liteworld.models.train import atomic_save
from liteworld.v2.diagnostics import calibrate
from liteworld.v2.train import setup

SEEDS = [131, 317, 719]
METHODS = ["direct", "latent", "ordinary", "unranked", "blind", "one", "uniform", "focus", "small"]


def prepare(method, train, obs):
    x, u, y = train
    if method in ("ordinary", "costObs"):
        x, u, y = obs
        return x, u[:, None], y[:, None]
    if method == "one":
        i = torch.arange(len(x))
        j = torch.randint(0, 6, (len(x),), generator=torch.Generator().manual_seed(71))
        u, y = u[i, j, None], y[i, j, None]
    if method in ("uniform", "focus", "small"):
        keep = torch.arange(len(x)) % 8 < 4
        if method == "focus":
            keep = ~keep
        if method == "small":
            keep = torch.arange(len(x)) < 504
        x, u, y = x[keep], u[keep], y[keep]
    return x, u[:, :, None].expand(-1, -1, H, -1), y


def fit(method, seed, train, val, obs, pilot=False):
    setup(seed)
    tag = ("pilot_" if pilot else "") + method + "_" + str(seed)
    bestpath = RUN / (tag + ".pt")
    last = RUN / (tag + ".last.pt")
    report = OUT / (tag + ".json")
    if report.exists() and bestpath.exists():
        return
    st = time.monotonic()
    x, u, y = (a.cuda() for a in prepare(method, train, obs))
    vx, vu, vy = (a.cuda() for a in prepare("direct", val, None))
    m = Model(method if method in ("latent", "blind") else "direct").cuda()
    m.mu.copy_(x.mean(0))
    m.sd.copy_(x.std(0).clamp_min(0.035))
    opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0.004)
    rank = 0.0 if method in ("ordinary", "one", "unranked", "costObs") else 0.025
    log = []
    best = 1e6
    epoch = 0
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=True)
        m.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        log, best, epoch = ck["resume"]
    torch.cuda.reset_peak_memory_stats()
    for i in range(len(log) + 1, 31):
        if i - epoch > 6:
            break
        torch.manual_seed(seed * 1000 + i)
        start = time.monotonic()
        ids = torch.randperm(len(x), device="cuda")
        batch = 768 // u.size(1)
        m.train()
        for a in ids.split(batch):
            loss, _, _ = objective(m, x[a], u[a], y[a], rank)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            opt.step()
        torch.cuda.synchronize()
        dt = time.monotonic() - start
        m.eval()
        with torch.inference_mode():
            loss, p, t = objective(m, vx, vu, vy, 0)
            score = loss.item()
            br = (p - t).square().mean().item()
        log.append(
            dict(epoch=i, val=score, brier=br, seconds=dt, branches_s=len(ids) * u.size(1) / dt)
        )
        if score < best:
            best = score
            epoch = i
            cal = [calibrate(a, b).tolist() for a, b in zip(p.cpu().numpy().T, t.cpu().numpy().T)]
            atomic_save(
                dict(arch=m.arch, cal=cal, state=m.state_dict(), seed=seed, epoch=i), bestpath
            )
        atomic_save(
            dict(state=m.state_dict(), opt=opt.state_dict(), resume=(log, best, epoch)), last
        )
    rec = dict(
        method=method,
        seed=seed,
        params=sum(a.numel() for a in m.parameters()),
        groups=len(x),
        branches=len(x) * u.size(1),
        valid_ticks=int(y[..., 14].sum()),
        best=best,
        epoch=epoch,
        rank=rank,
        log=log,
        wall=time.monotonic() - st,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    write(report, rec)
    print(tag, epoch, best, rec["wall"], rec["peak_mib"], flush=True)


def train(pilot=False):
    tr = dataset("train", 63 if pilot else 625)
    val = dataset("val", 64)
    assert len(tr[0]) == (504 if pilot else 5000) and len(val[0]) == 512
    obs = None
    for seed in SEEDS[:1] if pilot else SEEDS:
        for method in METHODS[:2] if pilot else METHODS:
            if method == "ordinary" and obs is None:
                obs = conventional()
            fit(method, seed, tr, val, obs, pilot)
