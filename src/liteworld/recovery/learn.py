"""Paired adaptation with the archived direct architecture, scaling and losses."""

import json
import time

import numpy as np
import torch

from liteworld.cf.evidence import outcomes, rates
from liteworld.cf.model import Model, objective, predict
from liteworld.cf.model import load as prior
from liteworld.cf.train import SEEDS, atomic_save, calibrate, setup, write
from liteworld.recovery.acquire import ARMS, load, table
from liteworld.recovery.oracle import OUT, RUN


def name(arm, n, seed):
    return f"{arm}_{n}_{seed}"


def model(arm, n, seed):
    if arm == "prior":
        return prior("direct", seed)
    ck = torch.load(RUN / (name(arm, n, seed) + ".pt"), weights_only=True, map_location="cpu")
    m = Model("direct")
    m.load_state_dict(ck["state"])
    return m.eval(), torch.tensor(ck["cal"], dtype=torch.float32)


def fit(arm, n, seed, data, val):
    tag = name(arm, n, seed)
    path = RUN / (tag + ".pt")
    last = RUN / (tag + ".last.pt")
    report = OUT / (tag + ".json")
    if path.exists() and report.exists():
        return
    setup(seed)
    tic = time.monotonic()
    net = prior("direct", seed)[0].cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003, weight_decay=0.004)
    log = []
    best = 1e6
    if last.exists():
        ck = torch.load(last, weights_only=True, map_location="cpu")
        net.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        log, best = ck["log"], ck["best"]
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(len(log) + 1, 13):
        net.train()
        torch.manual_seed(seed * 1000 + epoch)
        start = time.monotonic()
        for idx in torch.randperm(n * 5, device="cuda").split(48):
            opt.zero_grad(set_to_none=True)
            loss = objective(net, *(a[idx] for a in data), 0.025)[0]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        torch.cuda.synchronize()
        duration = time.monotonic() - start
        net.eval()
        with torch.inference_mode():
            score, p, y = objective(net, *val, 0)
            score = float(score)
        log.append(dict(epoch=epoch, loss=score, seconds=duration))
        if score < best:
            best = score
            cal = [calibrate(a, b).tolist() for a, b in zip(p.cpu().numpy().T, y.cpu().numpy().T)]
            atomic_save(dict(epoch=epoch, state=net.state_dict(), cal=cal), path)
        atomic_save(dict(state=net.state_dict(), opt=opt.state_dict(), log=log, best=best), last)
    write(
        report,
        dict(
            arm=arm,
            n=n,
            seed=seed,
            updates=12 * n * 5 // 48,
            best=best,
            log=log,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            wall=time.monotonic() - tic,
        ),
    )
    print(tag, best, flush=True)


def train():
    assert json.loads((OUT / "gate.json").read_text())["go"]
    val = tuple(t.cuda() for t in load(930000))
    for n in (48, 192):
        for arm in ARMS:
            data = tuple(t.cuda() for t in load(920000, arm, n))
            for seed in SEEDS:
                fit(arm, n, seed, data, val)


@torch.inference_mode()
def diagnose():
    torch.set_num_threads(1)
    x, u, y = load(940000)
    events, bad, dx, _ = outcomes(y.numpy())
    mask = bad[:, :, None] > bad[:, None, :]
    rows = []
    counts = []
    for arm, n in [("prior", 0)] + [(a, n) for a in ARMS for n in (48, 192)]:
        for seed in SEEDS:
            m, cal = model(arm, n, seed)
            p, s = predict(m, cal, x.repeat_interleave(4, 0), u.flatten(0, 1))
            p = p.numpy().reshape(-1, 4, 3)
            risk = p[:, :, 1] + 0.7 * p[:, :, 2]
            delta = risk[:, :, None] - risk[:, None, :]
            hits = mask * ((delta > 0) + 0.5 * (delta == 0))
            pick = (np.arange(len(x)), risk.argmin(1))
            regret = bad[pick] - bad.min(1)
            for j in range(len(x) // 5):
                z = slice(j * 5, j * 5 + 5)
                counts.append(
                    dict(
                        arm=arm,
                        n=n,
                        fit=seed,
                        source=940000 + j,
                        correct=hits[z].sum(),
                        pairs=mask[z].sum(),
                        regret=regret[z].mean(),
                        fall_brier=np.mean((p[z, :, 1] - events[z, :, 1]) ** 2),
                        contact_brier=np.mean((p[z, :, 2] - events[z, :, 2]) ** 2),
                        discordant=int((bad[z].max(1) > bad[z].min(1)).sum()),
                        possible=int((bad[z, 0] > bad[z].min(1)).sum()),
                        selected=int((bad[z, 0] > bad[pick][z]).sum()),
                        harmed=int((bad[z, 0] < bad[pick][z]).sum()),
                    )
                )
            for i, event in enumerate(["instability", "fall", "contact"]):
                rows.append(
                    dict(
                        arm=arm,
                        sources=n,
                        fit=seed,
                        event=event,
                        concordance=hits.sum() / mask.sum(),
                        pairs=mask.sum(),
                        regret=regret.mean(),
                        selected_dx=dx[pick].mean(),
                        **rates(p[:, :, i].ravel(), events[:, :, i].ravel(), 0.2),
                    )
                )
    table(OUT / "predict.csv", rows)
    table(OUT / "pairs.csv", counts)
