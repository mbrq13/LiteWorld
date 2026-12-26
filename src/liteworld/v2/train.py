"""Throughput-constrained architecture selection, early stopping and calibration."""

import json
import resource
import subprocess
from time import perf_counter as now

import numpy as np
import torch

from liteworld.models.train import atomic_save
from liteworld.v2.data import CFG, OUT, RUN, write
from liteworld.v2.model import Cache, Predictor, losses


def setup(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def sample_monitor(name):
    handle = (RUN / f"{name}_gpu.csv").open("w")
    return subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=timestamp,utilization.gpu,memory.used,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
            "-lms",
            "500",
        ],
        stdout=handle,
    )


def stop_monitor(p, name):
    p.terminate()
    p.wait()
    x = np.genfromtxt(RUN / f"{name}_gpu.csv", delimiter=",", usecols=(1, 2, 3, 4), ndmin=2)
    if not len(x):
        return {}
    return dict(
        samples=len(x),
        util_mean=x[:, 0].mean(),
        util_p95=np.percentile(x[:, 0], 95),
        gpu_total_peak_mib=x[:, 1].max(),
        max_temp_c=x[:, 2].max(),
        mean_watts=x[:, 3].mean(),
    )


def profile():
    setup(CFG["seed"])
    start = now()
    data = Cache("pilot", "train")
    torch.cuda.synchronize()
    load = now() - start
    rows = []
    free = torch.cuda.mem_get_info()[0] / 2**20
    for arch, length in [("gru", 6), ("gru", 10), ("attention", 10), ("rssm", 10)]:
        net = Predictor(arch, length).cuda()
        net.stats(data)
        opt = torch.optim.AdamW(net.parameters(), lr=0.001)
        for size in [128, 256, 512, 1024]:
            try:
                torch.cuda.reset_peak_memory_stats()
                idx = torch.arange(size, device="cuda")
                splits = []
                for j in range(14):
                    torch.cuda.synchronize()
                    a = now()
                    batch = data.batch(idx, length)
                    torch.cuda.synchronize()
                    b = now()
                    opt.zero_grad(set_to_none=True)
                    loss, *_ = losses(net, batch)
                    loss.backward()
                    opt.step()
                    torch.cuda.synchronize()
                    if j >= 4:
                        splits.append([1000 * (b - a), 1000 * (now() - a)])
                fetch, ms = np.median(splits, 0)
                mem = torch.cuda.max_memory_allocated() / 2**20
                row = dict(
                    arch=arch,
                    length=length,
                    batch=size,
                    fetch_ms=fetch,
                    batch_ms=ms,
                    windows_s=1000 * size / ms,
                    mib=mem,
                )
                print(row, flush=True)
                rows.append(row)
                if mem > min(900, free * 0.35):
                    break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                break
        del net, opt
    selected = {}
    for r in rows:
        key = f"{r['arch']}{r['length']}"
        if r["mib"] < free * 0.55 and (
            key not in selected or r["windows_s"] > 1.08 * selected[key]["windows_s"]
        ):
            selected[key] = r
    write(OUT / "profile.json", dict(rows=rows, selected=selected, load_s=load, free_mib=free))


def load(name, device="cpu"):
    ck = torch.load(RUN / f"{name}.pt", map_location="cpu", weights_only=True)
    net = Predictor(**ck["spec"])
    net.load_state_dict(ck["state"])
    return net.eval().to(device)


def fit(name, spec, train, val, epochs, patience, seed, batch):
    setup(seed)
    ckpath = RUN / f"{name}.last.pt"
    bestpath = RUN / f"{name}.pt"
    net = Predictor(**spec).cuda()
    net.stats(train)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.002)
    best = float("inf")
    be = 0
    logs = []
    if ckpath.exists():
        ck = torch.load(ckpath, map_location="cpu", weights_only=True)
        assert ck["spec"] == spec and ck["seed"] == seed and ck["batch"] == batch
        opt.load_state_dict(ck["opt"])
        net.load_state_dict(ck["state"])
        best, be, logs = ck["best"], ck["be"], ck["logs"]
    torch.cuda.reset_peak_memory_stats()
    report = OUT / f"{name}.json"
    start = now()
    if report.exists() and (len(logs) >= epochs or len(logs) - be >= patience):
        return json.loads(report.read_text())
    gpu = sample_monitor(name)
    length = spec["length"]

    def get(data, ids):
        return data.batch(ids, length, spec["vision"])

    try:
        for epoch in range(len(logs) + 1, epochs + 1):
            if epoch - 1 - be >= patience:
                break
            net.train()
            torch.manual_seed(seed * 1000 + epoch)
            ids = torch.randperm(len(train.ids), device="cuda")
            total = torch.zeros((), device="cuda")
            t = now()
            for part in ids.split(batch):
                opt.zero_grad(set_to_none=True)
                loss, _, _ = losses(net, get(train, part))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                total += loss.detach() * len(part)
            train_loss = total.item() / len(ids)
            wall = now() - t
            net.eval()
            with torch.inference_mode():
                accum = torch.zeros(3, device="cuda")
                for part in torch.arange(len(val.ids), device="cuda").split(batch):
                    _, terms, _ = losses(net, get(val, part), training=spec["steps"] == 1)
                    accum += terms * len(part)
                scores = (accum / len(val.ids)).tolist()
            score = scores[0] + 0.7 * scores[1] + (0.2 * scores[2] if spec["aux"] else 0.0)
            logs.append(
                dict(
                    epoch=epoch,
                    train=train_loss,
                    score=score,
                    val=scores,
                    windows_s=len(ids) / wall,
                    batch_ms=wall * 1000 / len(ids.split(batch)),
                    wall_s=wall,
                )
            )
            if score < best:
                best, be = score, epoch
                atomic_save(
                    dict(spec=spec, state=net.state_dict(), seed=seed, epoch=epoch), bestpath
                )
            atomic_save(
                dict(
                    spec=spec,
                    state=net.state_dict(),
                    opt=opt.state_dict(),
                    best=best,
                    be=be,
                    logs=logs,
                    seed=seed,
                    batch=batch,
                ),
                ckpath,
            )
            if epoch % 3 == 0:
                print(name, epoch, round(score, 4), round(len(ids) / wall), flush=True)
    finally:
        monitor = stop_monitor(gpu, name)
    peak = torch.cuda.max_memory_allocated() / 2**20
    net = load(name)
    h, d, u, *_ = get(val, torch.arange(1, device="cuda"))
    h, u = h.cpu(), u.cpu()
    d = d.cpu() if d is not None else None
    lat = []
    with torch.inference_mode():
        for i in range(110):
            t = now()
            net.rollout(h[:, -1, :9], net.encode(h, d)[0], u)
            lat.append(1000 * (now() - t))
    rec = dict(
        spec=spec,
        seed=seed,
        batch=batch,
        best=best,
        epoch=be,
        logs=logs,
        params=sum(p.numel() for p in net.parameters()),
        mib=peak,
        p50_ms=np.median(lat[10:]),
        p95_ms=np.percentile(lat[10:], 95),
        rss_mib=resource.getrusage(0).ru_maxrss / 1024,
        monitor=monitor,
        wall_s=now() - start,
    )
    write(report, rec)
    print(name, be, best, rec["p95_ms"], peak, flush=True)
    return rec


def train(stage):
    setup(CFG["seed"])
    start = now()
    tr, va = [Cache(stage, k) for k in ("train", "val")]
    print("cached", len(tr.ids), len(va.ids), now() - start, flush=True)
    profile_data = json.loads((OUT / "profile.json").read_text())["selected"]
    if stage == "pilot":
        candidates = {}
        for key, row in profile_data.items():
            spec = Predictor(row["arch"], row["length"]).spec
            b = min(row["batch"], 256)
            r = fit("pilot_" + key, spec, tr, va, 14, 4, CFG["seed"], b)
            # Equal pilot update budget. Small time/memory penalties in normalized loss units.
            candidates[key] = (
                r["best"]
                + 0.005 * r["p95_ms"]
                + 0.00001 * r["mib"]
                + 0.0001 * np.median([v["batch_ms"] for v in r["logs"]])
            )
        selected = min(candidates, key=candidates.get)
        write(OUT / "choice.json", dict(scores=candidates, selected=selected))
        print(selected, flush=True)
    else:
        key = json.loads((OUT / "choice.json").read_text())["selected"]
        r = profile_data[key]
        base = Predictor(r["arch"], r["length"]).spec
        experiments = (
            {"V25": {}, "current": {"length": 1}, "noaux": {"aux": False}, "single": {"steps": 1}}
            if stage == "subset"
            else {"V": {}, "P": {"vision": False, "aux": False}}
        )
        for name, changes in experiments.items():
            spec = {**base, **changes}
            fit(name, spec, tr, va, 18 if stage == "subset" else 23, 5, CFG["seed"], r["batch"])
