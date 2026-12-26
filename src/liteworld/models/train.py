import json
import resource
import time
from pathlib import Path

import torch

from liteworld.data.windows import tensors
from liteworld.models.world import World, restore


def atomic_save(payload, path):
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def objective(pred, y, scale):
    loss = ((pred - y) / scale).square()
    return 0.35 * loss[:, 0].mean() + 0.65 * loss.mean()


def fit(stage, name, cfg, train, val):
    device = train[0].device
    context = name != "plain"
    horizon = 1 if name == "single" else cfg["horizon"]
    seed = cfg["seeds"][int(name[-1])] if name.startswith("ctx") else cfg["seeds"][0]
    torch.manual_seed(seed)
    model = World(context, cfg["history"]).to(device)
    model.normalize_from_train(*train)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=0.001)
    folder = Path("runs") / stage
    folder.mkdir(exist_ok=True, parents=True)
    last, best = folder / f"{name}.last.pt", folder / f"{name}.pt"
    logs = []
    minimum, best_epoch, wall, cpu = float("inf"), 0, 0.0, 0.0
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=True)
        assert ck["cfg"] == cfg
        model.load_state_dict(ck["state"])
        optimizer.load_state_dict(ck["optimizer"])
        logs, minimum, best_epoch, wall, cpu = (
            ck[k] for k in ("logs", "minimum", "best_epoch", "wall", "cpu")
        )
    resumed_epochs = len(logs)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0, c0 = time.monotonic(), time.process_time()
    for epoch in range(len(logs) + 1, cfg["epochs"] + 1):
        if epoch - 1 - best_epoch >= cfg["patience"]:
            break
        model.train()
        total = torch.zeros((), device=device)
        g = torch.Generator().manual_seed(seed * 1000 + epoch)
        ids = torch.randperm(len(train[0]), generator=g).to(device)
        for idx in ids.split(cfg["batch"]):
            s, h, u, y = (x.index_select(0, idx) for x in train)
            pred = model(s, h, u[:, :horizon])
            loss = objective(pred, y[:, :horizon], model.sd)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.detach() * len(idx)
        model.eval()
        with torch.no_grad():
            vs, vh, vu, vy = val
            score = float(objective(model(vs, vh, vu[:, :horizon]), vy[:, :horizon], model.sd))
        logs.append(dict(epoch=epoch, train=float(total) / len(ids), val=score))
        payload = dict(
            state=model.state_dict(),
            cfg=cfg,
            context=context,
            seed=seed,
            epoch=epoch,
            horizon=horizon,
            stage=stage,
            name=name,
        )
        if score < minimum:
            minimum, best_epoch = score, epoch
            atomic_save(payload, best)
        atomic_save(
            dict(
                **payload,
                optimizer=optimizer.state_dict(),
                logs=logs,
                minimum=minimum,
                best_epoch=best_epoch,
                wall=wall + time.monotonic() - t0,
                cpu=cpu + time.process_time() - c0,
            ),
            last,
        )
        if epoch % 10 == 0:
            print(name, logs[-1], flush=True)
    model = restore(best, device)
    with torch.no_grad():
        rmse = (model(*val[:3]) - val[3]).square().mean(0).sqrt().tolist()
    report = dict(
        name=name,
        stage=stage,
        train_windows=len(train[0]),
        val_windows=len(val[0]),
        seed=seed,
        params=sum(p.numel() for p in model.parameters()),
        best_epoch=best_epoch,
        best_loss=minimum,
        validation_rmse=rmse,
        wall_s=wall + time.monotonic() - t0,
        cpu_s=cpu + time.process_time() - c0,
        gpu_allocated_mib=torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0,
        rss_mib=resource.getrusage(0).ru_maxrss / 1024,
        device=str(device),
        curve=logs,
    )
    print(name, best_epoch, minimum, rmse[-1][:3], report["wall_s"], flush=True)
    path = Path(f"results/{stage}_{name}.json")
    if not path.exists() or len(logs) > resumed_epochs:
        path.write_text(json.dumps(report, indent=2))


def train_all(stage, cfg, names, device="auto"):
    torch.set_num_threads(1)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.use_deterministic_algorithms(True)
    data = [tensors(stage, split, cfg, device) for split in ("train", "val")]
    for name in names:
        fit(stage, name, cfg, *data)
