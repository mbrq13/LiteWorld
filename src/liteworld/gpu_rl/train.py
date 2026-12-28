import os
import shutil
import time
from pathlib import Path

import torch

from liteworld.campaign.watchdog import log, persist, proc

from .env import Env
from .ppo import PPO


def load(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=True)


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    check = load(tmp)
    if not all(torch.isfinite(x).all() for x in check["net"].values()):
        raise FloatingPointError("invalid checkpoint")
    tmp.replace(path)


@torch.no_grad()
def validate(e, p):
    e.reset(e.age >= 0)
    e.group.copy_(e.rows % 5)
    e.speed.copy_(0.5 + 0.3 * (e.rows % 7) / 6)
    e.sign.copy_((e.rows % 2) * 2 - 1)
    e.leg.copy_(e.rows % 4)
    e.onset.fill_(50)
    e.level.fill_(1.21)
    alive = torch.ones_like(e.age, dtype=torch.bool)
    error = 0.0
    for _ in range(150):
        _, fall, _ = e.step(p.policy(e.observe()))
        alive &= ~fall
        error += torch.where(alive, e.error.clamp_max(2), 2.0)
    success = (alive & e.success).float().mean()
    return dict(
        success=float(success), fall=float((~alive).float().mean()), error=float(error.mean() / 150)
    )


def train(args):
    out = Path("runs/gpu_rl") / args.run
    out.mkdir(parents=True, exist_ok=True)
    path = out / "latest.pt"
    if args.command == "train" and path.exists():
        raise FileExistsError("use resume")
    state = load(path) if args.command == "resume" else {}
    k = state.get("steps", 0)
    cfg = state.get("cfg", dict(mode=args.mode, name=args.base, seed=args.seed, reward=args.reward))
    torch.manual_seed(cfg["seed"] + k)
    pid = proc(os.getpid())

    def heart(status, **info):
        persist(
            out / "progress.json",
            dict(
                run_id=args.run,
                process=pid,
                updated=time.time(),
                backend="warp",
                state=status,
                steps=k,
                target=args.steps,
                worlds=args.worlds,
                **info,
            ),
        )

    heart("COMPILING")
    e = Env(args.worlds, "warp", cfg["name"], cfg["mode"], cfg["reward"])
    val = Env(min(64, args.worlds), "warp", cfg["name"])
    net = PPO().cuda()
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    best = state.get("best", -1e9)
    if state:
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        e.level.copy_(state["level"])
        e.rate.copy_(state["rate"])

    def checkpoint(filename):
        save(
            out / filename,
            dict(
                cfg=cfg,
                steps=k,
                target=args.steps,
                net=net.state_dict(),
                opt=opt.state_dict(),
                level=e.level,
                rate=e.rate,
                best=best,
            ),
        )

    if not state:
        checkpoint("start.pt")
    if k and args.steps > state.get("target", args.steps):
        midfile = out / "middle.pt"
        if midfile.exists():
            midfile.replace(out / "prior-middle.pt")
    i = state.get("steps", 0) // (args.worlds * args.horizon)
    start = time.monotonic()
    initial = k
    episodes = falls = success = length = 0
    prev = [m[-1].weight.detach().clone() for m in (net.actor, net.critic)]
    heart("WARMING_UP")
    while k < args.steps:
        if shutil.disk_usage(".").free < 5 * 2**30:
            raise OSError("disk reserve")
        t = time.monotonic()
        batch, flags, parts = net.collect(e, args.horizon)
        torch.cuda.synchronize()
        mid = time.monotonic()
        info = net.update(batch, flags, opt, args.batch)
        end = time.monotonic()
        k += args.worlds * args.horizon
        i += 1
        episodes += info["episodes"]
        falls += info["falls"]
        success += info["recoveries"]
        length += info["length_sum"]
        elapsed = end - start
        tps = (k - initial) / elapsed
        info.update(
            update=i,
            tps=tps,
            physics_sps=tps * 10,
            eta=(args.steps - k) / tps,
            rollout_s=mid - t,
            ppo_s=end - mid,
            level=float(e.level),
            rates=e.rate.tolist(),
            total_episodes=episodes,
            fall_rate=falls / max(episodes, 1),
            recovery_rate=success / max(episodes, 1),
            mean_length=length / max(episodes, 1),
            components=parts.tolist(),
            allocated_MB=torch.cuda.memory_allocated() >> 20,
            reserved_MB=torch.cuda.memory_reserved() >> 20,
            actor_change=float((net.actor[-1].weight - prev[0]).detach().norm()),
            critic_change=float((net.critic[-1].weight - prev[1]).detach().norm()),
        )
        if i % 50 == 0 or k >= args.steps or i == 1:
            heart("EVALUATING", **info)
            score = validate(val, net)
            info["validation"] = score
            rank = score["success"] - 0.5 * score["fall"] - 0.1 * score["error"]
            if rank > best:
                best = rank
                checkpoint("best.pt")
        if i % 10 == 0 or i == 1 or k >= args.steps:
            checkpoint("latest.pt")
            if k >= args.steps / 2 and not (out / "middle.pt").exists():
                checkpoint("middle.pt")
        log(out / "metrics.jsonl", "update", steps=k, **info)
        heart("HEALTHY" if k < args.steps else "COMPLETED", **info)
