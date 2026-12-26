"""Episode-aware prediction diagnostics. Privileged probes only run after fitting."""

import csv
import json

import numpy as np
import torch

from liteworld.v2.data import CFG, OUT, write
from liteworld.v2.model import Cache
from liteworld.v2.train import load, setup

EVENTS = ("unstable", "fall", "collision")


def table(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def logit(x):
    x = np.clip(x, 1.0e-6, 1 - 1.0e-6)
    return np.log(x / (1 - x))


def calibrate(p, y):
    # Regularized Platt scaling on the validation event probability.
    x = np.stack([logit(p), np.ones(len(p))], 1).astype(float)
    coef = np.array([1.0, 0.0])
    for _ in range(30):
        prob = 1 / (1 + np.exp(-np.clip(x @ coef, -30, 30)))
        grad = x.T @ (prob - y) + coef
        hessian = (x.T * (prob * (1 - prob))) @ x + np.eye(2)
        coef -= np.linalg.solve(hessian, grad).clip(-1, 1)
        coef[0] = max(coef[0], 0.05)
    return coef


def calibrated(p, coef):
    return 1 / (1 + np.exp(-np.clip(logit(p) * coef[0] + coef[1], -30, 30)))


def rates(p, y, threshold):
    pos = y.sum()
    pred = p >= threshold
    tp = (y * pred).sum()
    order = np.argsort(-p)
    ys = y[order]
    cs = ys.cumsum()
    cuts = np.r_[p[order][1:] != p[order][:-1], True]
    recall = cs[cuts] / max(1, pos)
    precision = (cs / np.arange(1, len(y) + 1))[cuts]
    fpr = ((1 - ys).cumsum() / max(1, len(y) - pos))[cuts]
    ap = float(np.diff(np.r_[0, recall]) @ precision)
    auc = float(np.trapz(np.r_[0, recall], np.r_[0, fpr]))
    ece = 0.0
    for i in range(10):
        use = np.minimum((p * 10).astype(int), 9) == i
        if use.any():
            ece += use.mean() * abs(p[use].mean() - y[use].mean())
    return dict(
        n=len(y),
        positives=int(pos),
        prevalence=y.mean(),
        ap=ap,
        auc=auc,
        brier=((p - y) ** 2).mean(),
        ece=ece,
        threshold=threshold,
        precision=tp / max(1, pred.sum()),
        recall=tp / max(1, pos),
    )


@torch.no_grad()
def predict(net, data, swap=False):
    arrays = []
    for idx in torch.arange(len(data.ids), device=data.h.device).split(512):
        h, d, u, y, g, e, valid = data.batch(idx, net.spec["length"], net.spec["vision"])
        if swap:
            d = d.roll(len(d) // 2, 0)
        z, _ = net.encode(h, d)
        s = h[:, -1, :9]
        pred, _, geom = net.rollout(s, z, u)
        # First-event forecasting uses only u[t], repeated for 0.8 s. Future controls
        # are used exclusively to score conditional physical / geometry forecasts.
        _, hazard, _ = net.rollout(s, z, u[:, :1].expand_as(u))
        risk = net.risk(hazard)[:, -1]
        arrays.append(
            [
                x.cpu().numpy()
                for x in (pred - y, geom - g, risk, (e * valid[:, :, None]).amax(1), valid, z)
            ]
        )
    return [np.concatenate(x) for x in zip(*arrays)]


def evidence(data):
    labels = []
    relative = []
    for path, (start, end) in zip(data.files, data.ranges):
        with np.load(path) as d:
            record = json.loads(str(d["task"]))
        elapsed = np.arange(end - start + 1) - record["change"]
        labels.append(np.broadcast_to(record["physics"][:4], (len(elapsed), 4)))
        relative.append(elapsed)
    idx = data.ids[:, 0].cpu().numpy()
    return np.concatenate(labels)[idx], np.concatenate(relative)[idx]


def ridge(x, y, xt, yt):
    m = x.mean(0)
    sd = x.std(0).clip(0.01)
    a = (x - m) / sd
    b = (xt - m) / sd
    beta = np.linalg.solve(a.T @ a + 20 * np.eye(a.shape[1]), a.T @ (y - y.mean(0)))
    pred = b @ beta + y.mean(0)
    return 1 - ((pred - yt) ** 2).mean(0) / yt.var(0)


def probes(train, data, names):
    y, t = evidence(train)
    yt, tt = evidence(data)
    rows = []
    for name in ["current_observation", *names]:
        if name == "current_observation":
            z = train.h[train.ids[:, 0]].cpu().numpy()
            zt = data.h[data.ids[:, 0]].cpu().numpy()
        else:
            net = load(name, train.h.device)
            z = predict(net, train)[-1]
            zt = predict(net, data)[-1]
        for lo, hi in [(1, 5), (5, 10), (10, 60)]:
            i = t >= 5
            j = (tt >= lo) & (tt < hi)
            r = ridge(z[i], y[i], zt[j], yt[j])
            rows.append(
                dict(
                    encoder=name,
                    after_s=lo / 10,
                    end_s=hi / 10,
                    n=int(j.sum()),
                    **dict(zip(["friction", "load", "inertia", "motor"], r)),
                )
            )
    table(OUT / "probes.csv", rows)


def diagnostics(split):
    setup(CFG["seed"])
    data = Cache("full", split)
    calpath = OUT / "calibration.json"
    calibration = {} if split == "val" else json.loads(calpath.read_text())
    prior = np.zeros((len(data.e), 3), bool)
    events = data.e.cpu().numpy()
    for a, b in data.ranges:
        prior[a + 1 : b + 1] = np.cumsum(events[a:b], 0) > 0
    unseen = ~prior[data.ids[:, 0].cpu().numpy()]
    onset = []
    risk_rows = []
    rows = []
    adapt = []
    _, time = evidence(data)
    key = json.loads((OUT / "choice.json").read_text())["selected"]
    for name in ["pilot_" + key, "V25", "current", "single", "noaux", "P", "V", "V_shuffled"]:
        net = load(name.split("_shuffled")[0], "cuda")
        err, geo, p, y, valid, z = predict(net, data, name == "V_shuffled")
        if name == "V_shuffled":
            calibration[name] = calibration["V"]
        elif split == "val":
            calibration[name] = {}
        for j, event in enumerate(EVENTS):
            if split == "val" and name != "V_shuffled":
                coef = calibrate(p[:, j], y[:, j])
                cp = calibrated(p[:, j], coef)
                values = np.arange(0.01, 1, 0.01)
                tp = (cp[:, None] >= values) * y[:, j, None]
                f1 = 2 * tp.sum(0) / np.maximum(1, (cp[:, None] >= values).sum(0) + y[:, j].sum())
                calibration[name][event] = [
                    float(coef[0]),
                    float(coef[1]),
                    float(values[f1.argmax()]),
                ]
            params = calibration[name][event]
            corrected = calibrated(p[:, j], params)
            r = rates(corrected, y[:, j], params[-1])
            keep = unseen[:, j]
            onset.append(
                dict(model=name, event=event, **rates(corrected[keep], y[keep, j], params[-1]))
            )
            risk_rows.append(
                dict(model=name, event=event, raw_brier=((p[:, j] - y[:, j]) ** 2).mean(), **r)
            )
        for k in (0, 3, 7):
            idx = valid[:, k]
            rmse = np.sqrt((err[idx, k] ** 2).mean(0))
            rows.append(
                dict(
                    model=name,
                    lead=(k + 1) / 10,
                    n=int(idx.sum()),
                    vx=rmse[0],
                    vy=rmse[1],
                    yaw=rmse[2],
                    tilt_rmse=np.sqrt(np.mean(err[idx, k, 3:5] ** 2)),
                    height=rmse[7],
                    depth_m=4 * np.sqrt((geo[idx, k] ** 2).mean()) if net.spec["aux"] else None,
                    code_sd=z.std(0).mean(),
                )
            )
        for lo, hi in [(-5, 0), (0, 3), (3, 6), (6, 10), (10, 15)]:
            use = (time >= lo) & (time < hi)
            adapt.append(
                dict(
                    model=name,
                    from_s=lo / 10,
                    to_s=hi / 10,
                    n=int(use.sum()),
                    rmse=np.sqrt(np.mean((err[use, 0, :3] ** 2) @ [1.0, 1.0, 0.4])),
                )
            )
        print(name, rows[-1], flush=True)
    if split == "val":
        write(calpath, calibration)
    else:
        probes(Cache("subset", "train"), data, ["P", "V"])
    for group, records in [
        ("first_event", onset),
        ("forecast", rows),
        ("risk", risk_rows),
        ("adaptation", adapt),
    ]:
        table(OUT / f"{split}_{group}.csv", records)


def warnings_before_event(row, channel, threshold, horizon):
    """Score pre-onset decisions. Lead is measured to the end of the event tick."""
    e = np.asarray(row["events"], dtype=bool)
    p = np.asarray(row["risk"])[:, channel]
    hits = np.flatnonzero(e[:, channel])
    stop = int(hits[0]) + 1 if hits.size else len(e)
    # Terminal falls preclude any later events. Timeouts are right-censored.
    n = stop if e[-1, 1] else min(stop, max(0, len(e) - horizon + 1))
    labels = (stop - np.arange(n) <= horizon) & bool(hits.size)
    lead = None
    if hits.size:
        before = np.arange(max(0, stop - horizon), stop)
        alarms = before[p[before] >= threshold]
        lead = (stop - int(alarms[0])) / 10 if alarms.size else 0.0
    return p[:n], labels, lead


def policy_risk(records):
    """Post hoc reliability under replanning. No policy update uses these outcomes."""
    cal = json.loads((OUT / "calibration.json").read_text())
    scores = []
    for method in ["V2-P", "Guard", "V2-V", "RiskOnly", "V2-R"]:
        key = "P" if method in ("V2-P", "Guard") else "V"
        for j, event in enumerate(EVENTS):
            threshold = cal[key][event][-1]
            group = [
                warnings_before_event(r, j, threshold, CFG["horizon"])
                for r in records
                if r["method"] == method
            ]
            if not group:
                continue
            ps, ys, leads = zip(*group)
            leads = np.array([t for t in leads if t is not None])
            scores.append(
                dict(
                    method=method,
                    event=event,
                    episodes_with_event=len(leads),
                    warned=int((leads > 0).sum()),
                    warned_ge_300ms=int((leads >= 0.3).sum()),
                    median_lead_s=np.median(leads) if len(leads) else None,
                    **rates(np.concatenate(ps), np.concatenate(ys).astype(float), threshold),
                )
            )
    table(OUT / "final_policy_risk.csv", scores)
