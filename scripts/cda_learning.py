"""Development-only, one-decision comparison. Emit JSON to stdout."""

import hashlib
import io
import json
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from liteworld.campaign.learning import CONTEXTS, OBJECTIVES, fit
from liteworld.cc import learn

SEEDS = (11, 29, 47)
STEPS = 160
# Digests cover all sorted shards plus manifest, including action and field order.
DEVELOPMENT = {
    "train1": "a317f872c84f6b6b65e496a3061fd52ba817847646204ada6dc048a869461623",
    "validation": "92334a08b320bf628b31f4fc5e983954c6d5fdcaea9fe01d791020313d9f8e36",
}


def read(split):
    digest = DEVELOPMENT[split]
    with ZipFile("results/cc/replay.zip") as archive:
        names = sorted(n for n in archive.namelist() if n.startswith(f"datasets/cc/{split}/"))
        blocks = [archive.read(n) for n in names]
    if hashlib.sha256(b"".join(blocks)).hexdigest() != digest:
        raise ValueError(f"Expected 8082ab1 {split} development replay")
    shards = []
    for block in blocks[:-1]:
        with np.load(io.BytesIO(block)) as z:
            shards.append({k: z[k] for k in ("x", "c", "key", "kind", "early", "full")})
    data = {k: np.concatenate([s[k] for s in shards]) for k in shards[0]}
    # Validation adds switch in column 12, outside the training bank.
    data["full"] = data["full"][:, :12]
    np.testing.assert_array_equal(data["key"][::2], np.unique(data["key"]))
    np.testing.assert_array_equal(data["key"][::2], data["key"][1::2])
    np.testing.assert_array_equal(
        data["c"].reshape(-1, 2), np.tile([0, 1], (len(data["c"]) // 2, 1))
    )
    return data


def tensors(data):
    full = data["full"]
    return tuple(
        torch.as_tensor(a, dtype=torch.float32)
        for a in (data["x"], data["c"], full[:, :, 0], full[:, :, 4])
    )


def design():
    for context, objective in product(CONTEXTS, OBJECTIVES):
        yield context, objective, None, None
    for objective in ("paired", "risk"):
        for aux in ("motor", "shuffled", "response"):
            yield "behavior", objective, aux, None
        for source, context in product((0, 1), ("sensors", "behavior")):
            yield context, objective, None, source


@torch.inference_mode()
def evaluate(model, val, aux):
    x, c, _, _ = tensors(val)
    scores = model(x, c).numpy()
    if not np.isfinite(scores).all() or np.any(scores[:, 0] != 0):
        raise ValueError("Invalid scores")
    action = np.where(val["early"], 0, scores.argmax(1))
    h = model.encode(x, c)
    metrics = {}
    if aux in ("motor", "shuffled"):
        logits = model.motor(h[:, -1]).squeeze(-1).numpy()
        is_motor = val["kind"] == "actuator"
        delta = logits[is_motor, None] - logits[~is_motor]
        metrics["motor_auc"] = float((delta > 0).mean() + 0.5 * (delta == 0).mean())
    elif aux == "response":
        y = x[:, :, 21:33].diff(dim=1)
        err = y - model.predict_response(h, x)
        metrics["mse_over_persistence"] = float(err.square().sum() / y.square().sum())
    return action, metrics


def outcomes(val, action):
    y = val["full"]
    hit = y[np.arange(len(action)), action, 0].astype(bool)
    nominal = y[:, 0, 0].astype(bool)
    available = ~nominal & y[:, :, 0].any(1)
    saved = ~nominal & hit
    harm = nominal & ~hit
    skipped = available & (action == 0)
    wrong = available & ~hit & (action != 0)
    np.testing.assert_array_equal(available, saved | skipped | wrong)
    return dict(
        acted=action != 0,
        frozen=nominal,
        early=val["early"],
        available=available,
        no_success_in_bank=~nominal & ~available,
        saved=saved,
        skipped=skipped,
        wrong=wrong,
        harm=harm,
        pp=100.0 * (saved.astype(float) - harm),
        gain=y[np.arange(len(action)), action, 4] - y[:, 0, 4],
    )


def summarize(val, actions):
    rows = [outcomes(val, action) for action in actions]
    pp = np.stack([row["pp"] for row in rows])
    results = {}
    for name, mask in (("both", slice(None)), ("cts", val["c"] == 0), ("moe", val["c"] == 1)):
        results[name] = {
            k: np.mean([row[k][mask] for row in rows], axis=0).sum().item() for k in rows[0]
        }
        r = results[name]
        r["gain"] /= len(val["c"][mask])
        r["pp_by_seed"] = pp[:, mask].mean(1).tolist()
        r["pp"] = np.mean(r["pp_by_seed"])
        r["sd_pp"] = np.std(r["pp_by_seed"], ddof=1)
        r["family_pp"] = {
            k: pp[:, mask][:, val["kind"][mask] == k].mean() for k in np.unique(val["kind"])
        }
    return results, pp


def historical(val):
    """Attribute losses on validation with the archived models and frozen thresholds."""
    deploy = json.loads(Path("results/cc/deployment.json").read_text())
    if deploy["bank"] != list(range(12)) or val["early"].any():
        raise ValueError("Expected the historical bank and no early validation failures")
    stages = {k: [] for k in ("raw", "filtered", "selective", "risk")}
    for seed in SEEDS:
        params = deploy["calibration"][f"static_{seed}"]
        paths = [Path(f"runs/cc/{kind}_{seed}.pt") for kind in ("static", "static_risk")]
        for path in paths:
            if hashlib.sha256(path.read_bytes()).hexdigest() != deploy["weights"][path.name]:
                raise ValueError(f"Unexpected historical checkpoint {path}")
        scores, risk = [learn.predict(learn.load(p), val["x"], val["c"]) for p in paths]
        stages["raw"].append(scores.argmax(1))
        stages["filtered"].append(learn._propose(scores, risk, params["risk_cap"])[0])
        stages["selective"].append(learn.choose(scores, risk, params))
        stages["risk"].append(risk.argmin(1))
    return {name: summarize(val, actions)[0] for name, actions in stages.items()}


def opportunities(val):
    frozen = outcomes(val, np.zeros(len(val["c"]), dtype=int))
    return {
        name: {
            k: int((frozen["available"] & (val["c"] == c) & (val["kind"] == k)).sum())
            for k in np.unique(val["kind"])
        }
        for c, name in enumerate(("cts", "moe"))
    }


def contrasts(val, gains):
    """Pair methods and seeds. Resample whole validation keys within family."""
    rng = np.random.default_rng(8082)
    kinds = val["kind"][::2]
    groups = [np.flatnonzero(kinds == k) for k in np.unique(kinds)]
    samples = np.concatenate([rng.choice(g, (5000, len(g))) for g in groups], axis=1)
    pairs = [("behavior/paired", "behavior/absolute"), ("behavior/paired", "behavior/utility")]
    for target in ("paired", "risk"):
        base = f"behavior/{target}"
        pairs.extend((base, f"{mode}/{target}") for mode in ("identity", "sensors", "both"))
        pairs.extend((base + "/" + aux, base) for aux in ("response", "motor", "shuffled"))
        pairs.append((base + "/motor", base + "/shuffled"))
    pairs.append(("behavior/paired", "behavior/risk"))
    results = {}
    for a, b in pairs:
        delta = gains[a] - gains[b]
        key_delta = delta.mean(0).reshape(-1, 2).mean(1)
        results[f"{a} minus {b}"] = dict(
            pp=delta.mean(),
            sd_pp=delta.mean(1).std(ddof=1),
            interval=np.quantile(key_delta[samples].mean(1), [0.025, 0.975]).tolist(),
        )
    return results


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train, val = read("train1"), read("validation")
    if np.intersect1d(train["key"], val["key"]).size:
        raise ValueError("Overlapping keys")
    gains, summary = {}, {}
    for context, objective, aux, source in design():
        name = f"{context}/{objective}"
        if aux:
            name += "/" + aux
        if source is not None:
            name += f"/source{source}"
        mask = slice(None) if source is None else train["c"] == source
        data = tensors({k: v[mask] for k, v in train.items()})
        actions, diagnostics = [], []
        for seed in SEEDS:
            motor = torch.tensor(train["kind"] == "actuator", dtype=torch.float32)
            if aux == "shuffled":
                # Keep the controllers paired and the class count fixed.
                order = np.random.default_rng(seed).permutation(len(motor) // 2)
                motor = motor.reshape(-1, 2)[order].flatten()
            model = fit(
                *data,
                context=context,
                objective=objective,
                auxiliary="motor" if aux == "shuffled" else aux,
                motor=motor[mask] if aux in ("motor", "shuffled") else None,
                seed=seed,
                steps=STEPS,
            )
            action, diag = evaluate(model, val, aux)
            actions.append(action)
            diagnostics.append(diag)
        summary[name], gains[name] = summarize(val, actions)
        if aux:
            summary[name]["diagnostics"] = diagnostics
    print(
        json.dumps(
            dict(
                seeds=SEEDS,
                steps=STEPS,
                opportunities=opportunities(val),
                historical=historical(val),
                models=summary,
                contrasts=contrasts(val, gains),
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
