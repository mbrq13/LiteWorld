"""Retrospective replay and a separate prospective feasibility gate."""

import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from liteworld.cf.control import constrain
from liteworld.cf.data import RAD, ROOT, CourseSim, commands, course, restore, snap, write
from liteworld.cf.stats import read
from liteworld.v2.diagnostics import table

OUT = Path("results/recovery")
RUN = Path("runs/recovery")
SIM = None


def system():
    global SIM
    if SIM is None:
        SIM = CourseSim()
    return SIM


def scene(k):
    return course(k, ["mixed", "support"][k % 2])


def search(sim, states, end, lead, bank, key):
    t = end - lead
    ref = bank[0]
    n = lead + 5
    p = states[t]
    rng = np.random.default_rng(key)

    def run(u):
        restore(sim, t, p)
        x = sim.d.qpos[0]
        for i, a in enumerate(u):
            _, _, _, e = sim.advance(t + i, a)
            if e[1:].any():
                break
        dx = float(sim.d.qpos[0] - x)
        clear = not e[1:].any()
        ok = clear and dx >= 0.05 * n * ref[0]
        return (int(ok), int(clear), i + 1, dx, int(clear or i >= lead))

    def row(res):
        return dict(
            saved=max(r[0] for r in res),
            clear=max(r[1] for r in res),
            deadline=max(r[4] for r in res),
            ticks=sum(r[2] for r in res),
            best_dx=max(r[:4] for r in res)[-1],
        )

    const = row([run(np.tile(a, (n, 1))) for a in bank])
    pulse = row(
        [
            run(
                constrain(
                    ref,
                    ref
                    + np.array([-0.12, 0.65 * sign, 0])
                    * np.where(np.arange(n)[:, None] < lead, 1.0, -0.45),
                )
            )
            for sign in (-1, 1)
        ]
    )
    mean = np.zeros((2, 3))
    sd = RAD
    results = []
    for _ in range(2):
        knots = np.clip(rng.normal(mean, sd, (4, 2, 3)), -RAD, RAD)
        plans = constrain(ref, ref + knots[:, (np.arange(n) >= n // 2).astype(int)])
        batch = [run(u) for u in plans]
        elite = knots[sorted(range(4), key=batch.__getitem__, reverse=True)[:2]]
        results.extend(batch)
        mean = elite.mean(0)
        sd = np.maximum(0.06, elite.std(0))
    return dict(bank=const, pulse=pulse, cem=row(results))


def replay(k):
    dev = k >= 910000
    folder = RUN / "oracle"
    path = folder / f"{k}.json"
    if path.exists():
        return
    sim = system()
    c = scene(k) if dev else course(k)
    sim.begin(c)
    ref = np.array([c.speed, 0.0, 0.0])
    states = []
    rows = []
    if dev:
        for i in range(60):
            states.append(snap(sim))
            _, _, _, e = sim.advance(i, ref)
            if e[1:].any():
                end = i + 1
                lead = min(10, end)
                rows.append(
                    dict(
                        seed=k,
                        kind=c.kind,
                        end=end,
                        lead=lead,
                        fall=int(e[1]),
                        **search(sim, states, end, lead, commands(ref)[:6], k),
                    )
                )
                break
    else:
        with np.load(ROOT / "test" / f"{k}.npz") as f:
            h, ticks, ys, us, events = [f[name] for name in ("h", "t", "y", "u", "events")]
        rng = np.random.default_rng(k + 10000)
        for i in range(len(events)):
            if i % 9 == 0:
                a = commands(ref)[rng.choice([0, 0, 0, 1, 2, 3, 4, 5, 6])]
            np.testing.assert_array_equal(h[i + 1, -3:], a.astype("f"))
            states.append(snap(sim))
            _, _, _, e = sim.advance(i, a)
            np.testing.assert_array_equal(e, events[i])
        for t, y, bank in zip(ticks.tolist(), ys, us):
            fail = y[:, :, 10:12].any((1, 2))
            if not fail[0]:
                continue
            dt = int(np.where(y[0, :, 10:12].any(1))[0][0]) + 1
            prior = int(events[:t, 2].any())
            end = t + dt
            trace = states[:t] + [states[t]]
            restore(sim, t, states[t])
            for j in range(dt):
                s, _, _, e = sim.advance(t + j, ref)
                np.testing.assert_array_equal(e, y[0, j, 9:12])
                np.testing.assert_allclose(s, y[0, j, :9], atol=1e-6)
                trace.append(snap(sim))
            case = dict(
                seed=k,
                kind=c.kind,
                tick=t,
                lead0=dt,
                end=end,
                prior=prior,
                fall=int(e[1]),
                contact=int(e[2]),
                avoid=int(not fail.all()),
                unstable=int(np.any(events[max(0, t - 3) : t, 0])),
                after_push=int(0 <= end - 1 - c.impact <= 5),
                tilt=float(sim.rot[2, 2]),
                height=float(sim.height),
                leads=[],
            )
            if not prior:
                for lead in range(1, min(20, end) + 1):
                    case["leads"].append(
                        dict(lead=lead, **search(sim, trace, end, lead, bank, [k, t, lead]))
                    )
            rows.append(case)
    write(path, rows)


def gauge():
    rows = read("gauge_runs")
    data = []
    for robot in ["go2", "go2_moe"]:
        for kind in ["wave", "stairs_fd", "obstacle"]:
            for mode in ["base", "filter"]:
                subset = [
                    r for r in rows if (r["robot"], r["kind"], r["method"]) == (robot, kind, mode)
                ]
                assert len(subset) == 6
                data.append(
                    dict(
                        robot=robot,
                        kind=kind,
                        method=mode,
                        n=len(subset),
                        **{k: np.mean([float(r[k]) for r in subset]) for k in list(rows[0])[10:]},
                    )
                )
    table(OUT / "gauge.csv", data)


def main():
    gauge()
    (RUN / "oracle").mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    with mp.get_context("fork").Pool(4) as pool:
        for dev, ids in [(True, range(910000, 910048)), (False, range(730000, 730080))]:
            for i, _ in enumerate(pool.imap_unordered(replay, ids)):
                if i % 10 == 9:
                    print(i + 1, round(time.monotonic() - start), flush=True)
            rows = [r for k in ids for r in json.loads((RUN / "oracle" / f"{k}.json").read_text())]
            if dev:
                saved = sum(max(r[m]["saved"] for m in ("bank", "pulse", "cem")) for r in rows)
                outcome = dict(
                    n=len(rows),
                    saved=saved,
                    go=len(rows) >= 12 and saved >= 0.2 * len(rows),
                    rows=rows,
                )
                write(OUT / "gate.json", outcome)
                print("gate", len(rows), saved, flush=True)
            else:
                assert len(rows) == 123 and sum(r["avoid"] for r in rows) == 21
                tab = []
                for r in rows:
                    for a in r.pop("leads"):
                        tab.append(
                            dict(
                                seed=r["seed"],
                                tick=r["tick"],
                                lead=a["lead"],
                                fall=r["fall"],
                                **{
                                    m + "_" + k: v
                                    for m in ("bank", "pulse", "cem")
                                    for k, v in a[m].items()
                                },
                                union=max(a[m]["saved"] for m in ("bank", "pulse", "cem")),
                            )
                        )
                table(OUT / "incidents.csv", rows)
                table(OUT / "search.csv", tab)
                curves = []
                for event in ["all", "fall", "contact"]:
                    for lead in range(1, 21):
                        g = [
                            r
                            for r in tab
                            if r["lead"] == lead
                            and (event == "all" or r["fall"] == int(event == "fall"))
                        ]
                        curves.append(
                            dict(
                                event=event,
                                ms=100 * lead,
                                n=len(g),
                                **{
                                    k: sum(r[k] for r in g)
                                    for k in tab[0]
                                    if k.endswith(("_saved", "_clear", "_deadline", "union"))
                                },
                            )
                        )
                table(OUT / "curves.csv", curves)


if __name__ == "__main__":
    main()
