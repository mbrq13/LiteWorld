"""Local only. Never invokes an agent or changes provider settings."""

import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from liteworld.campaign.watchdog import LABEL, lock, log, persist, proc, read, same_process

from .cli import ROOT


def telemetry():
    fields = "temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw"
    data = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        .splitlines()[0]
        .split(",")
    )
    return dict(
        zip(fields.split(","), map(float, data)),
        free_GB=shutil.disk_usage(".").free / 2**30,
        load=os.getloadavg()[0],
        available_MB=int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
        // 1024,
    )


def classify(code, progress, age, stderr):
    if code is not None:
        if code == 0 and progress.get("state") == "COMPLETED":
            return "COMPLETED"
        if "out of memory" in stderr.lower():
            return "OOM"
        if "FloatingPointError" in stderr:
            return "NUMERICAL_ERROR"
        return "FAILED"
    if age > (1800 if progress.get("state") == "COMPILING" else 360):
        return "STALLED"
    return progress.get("state", "RUNNING")


def run_child(cmd, out, deadline, queue, interval=90):
    out.mkdir(parents=True, exist_ok=True)
    console = out / "console.log"
    if console.exists():
        console.replace(out / "previous.log")
    with console.open("w") as stream:
        with subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT) as child:
            who = proc(child.pid)
            start = time.time()
            try:
                while True:
                    try:
                        code = child.wait(timeout=max(0.1, min(interval, deadline - time.time())))
                    except subprocess.TimeoutExpired:
                        code = None
                    progress = read(out / "progress.json", {})
                    if (
                        progress.get("process", {}).get("birth") != who["birth"]
                        or progress.get("process", {}).get("pid") != child.pid
                    ):
                        progress = {}
                    state = classify(
                        code,
                        progress,
                        time.time() - progress.get("updated", start),
                        console.read_text()[-3000:] if code else "",
                    )
                    try:
                        hardware = telemetry()
                    except (OSError, ValueError, subprocess.SubprocessError, IndexError):
                        hardware = {}
                    if code is None:
                        if time.time() >= deadline:
                            state = "BUDGET"
                        elif hardware.get("temperature.gpu", 0) >= 88:
                            state = "THERMAL_WARNING"
                        elif hardware.get("free_GB", 10) < 5:
                            state = "DISK"
                    row = dict(
                        queue,
                        process=who,
                        status=state,
                        hardware=hardware,
                        progress=progress,
                        updated=time.time(),
                    )
                    persist(ROOT / "queue.json", row)
                    log(ROOT / "watch.jsonl", state, **row)
                    if code is not None or state in (
                        "STALLED",
                        "THERMAL_WARNING",
                        "BUDGET",
                        "DISK",
                    ):
                        return state
            finally:
                if child.poll() is None and same_process(who):
                    child.terminate()
                    try:
                        child.wait(timeout=12)
                    except subprocess.TimeoutExpired:
                        child.kill()


def choose():
    rows = read(Path("results/gpu_rl/benchmark.json"))
    return max(
        (r for r in rows if r["used_MB"] < 3000 and 0.22 < r["mean_height"] < 0.50),
        key=lambda r: statistics.median(r["tps"]),
    )["n"]


def supervise(path):
    cfg = read(path)
    assert LABEL.fullmatch(cfg["prefix"]) and 0 < cfg["budget_hours"] <= 24
    with lock(ROOT / "monitor.lock") as claim:
        if claim is None:
            raise SystemExit("watchdog already running")
        registry = ROOT / (cfg["prefix"] + ".json")
        record = read(
            registry,
            dict(
                deadline=time.time() + 3600 * cfg["budget_hours"], done=[], scores={}, attempts={}
            ),
        )
        persist(registry, record)
        deadline = record["deadline"]
        for mode in [*cfg["jobs"], "extend"]:
            if mode in record["done"]:
                continue
            if time.time() >= deadline:
                break
            base = max(record["scores"], key=record["scores"].get) if mode == "extend" else mode
            assert base in ("uniform", "diverse", "sgs")
            run = cfg["prefix"] + "-" + base
            out = ROOT / run
            target = cfg["extend_to"] if mode == "extend" else cfg["steps"]
            queue = dict(
                run_id=run, phase=mode, target=target, deadline=deadline, done=record["done"]
            )
            worlds = choose()
            for retry in range(record["attempts"].get(mode, 0), 3):
                if time.time() >= deadline:
                    break
                last = read(out / "progress.json", {})
                if (
                    last.get("steps", 0) >= target
                    and last["state"] == "COMPLETED"
                    and (out / "latest.pt").exists()
                ):
                    break
                if last.get("process") and same_process(last["process"]):
                    raise RuntimeError("live trainer exists")
                action = "resume" if (out / "latest.pt").exists() else "train"
                cmd = [
                    sys.executable,
                    "-u",
                    "-m",
                    "liteworld.cli",
                    "gpu-rl",
                    action,
                    "--run",
                    run,
                    "--mode",
                    base,
                    "--worlds",
                    str(worlds),
                    "--steps",
                    str(target),
                    "--seed",
                    str(cfg["seed"]),
                ]
                persist(ROOT / "queue.json", dict(queue, status="STARTING", updated=time.time()))
                state = run_child(cmd, out, deadline, queue)
                if state == "COMPLETED":
                    break
                if state == "BUDGET":
                    return
                if state == "OOM":
                    worlds = max(8, worlds // 2)
                record["attempts"][mode] = retry + 1
                persist(registry, record)
                if retry < 2:
                    time.sleep(180 if state == "THERMAL_WARNING" else 30)
            else:
                event_id = run + "-" + mode + "-blocked"
                if not (ROOT / event_id).exists():
                    persist(
                        ROOT / event_id,
                        dict(queue, event_id=event_id, status="AWAITING_ENGINEERING"),
                    )
                persist(ROOT / "queue.json", read(ROOT / event_id))
                return
            if time.time() >= deadline:
                break
            s = read(out / "progress.json")["validation"]
            record["scores"][base] = s["success"] - 0.5 * s["fall"] - 0.1 * s["error"]
            record["done"].append(mode)
            persist(registry, record)
            if time.time() < deadline:
                for command in ("evaluate", "visualize") if mode == "extend" else ("evaluate",):
                    persist(
                        ROOT / "queue.json",
                        dict(queue, status=command.upper(), updated=time.time()),
                    )
                    subprocess.run(
                        [
                            ".venv/bin/python",
                            "-m",
                            "liteworld.cli",
                            "gpu-rl",
                            command,
                            "--run",
                            run,
                        ],
                        check=True,
                        timeout=max(1, deadline - time.time()),
                    )
        persist(
            ROOT / "queue.json",
            dict(record, status="COMPLETED" if "extend" in record["done"] else "BUDGET"),
        )
