"""Diagnostic keys and synthetic arrays only. No fitting."""

import json
from pathlib import Path

import numpy as np
import pytest

from liteworld.cc import screen, study


def test_splits_and_expansion():
    grid = {k: [v[0]] for k, v in screen.LEVELS.items()}
    keys = []
    for split in range(1, 10):
        sample = screen.jobs(split, grid, 160)
        for a, b in zip(sample[::2], sample[1::2]):
            assert a[:4] == b[:4] and (a[4], b[4]) == (0, 1)
            keys.append(screen.key(split, a[1], a[3]))
    assert len(keys) == len(set(keys))
    rows = [
        dict(kind=k, level=v, early=0, success=1)
        for k, levels in screen.LEVELS.items()
        for v in levels
    ]
    extra = screen.expand(rows)
    assert extra["friction"] == [1] and extra["impulse"] == [48]
    assert screen.closest(rows[:5])["level"] == 8
    rows[1]["success"] = 0.01
    assert screen.expand(rows)["impulse"] == [11]
    rows[1]["success"] = 0.5
    assert "impulse" not in screen.expand(rows)


def test_resumption_and_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(screen, "DATA", tmp_path)
    monkeypatch.setattr(screen, "OUT", tmp_path / "out")

    class Pool:
        def map(self, fn, tasks, chunksize):
            return [fn(t) for t in tasks]

    tasks = [5, 6, 7]
    first = screen.collect(Pool(), "new", tasks, lambda i: dict(steps=i), chunk=2)
    second = screen.collect(None, "new", tasks, chunk=2)
    np.testing.assert_array_equal(first["steps"], second["steps"])
    with pytest.raises(ValueError):
        screen.collect(None, "new", [5, 6, 8], chunk=2)
    path = tmp_path / "config.json"
    study.locked(path, dict(arr=(1, 2)))
    study.locked(path, dict(arr=[1, 2]))
    with pytest.raises(ValueError):
        study.locked(path, dict(arr=(1, 3)))
    assert json.loads(path.read_text()) == {"arr": [1, 2]}


def test_roll_in_reuse_and_indices(monkeypatch):
    def fake(pool, name, tasks, fn, chunk):
        return np.array(tasks)

    monkeypatch.setattr(study, "collect", fake)
    actions = {"a": [1, 2], "b": [1, 1], "c": [0, 1]}
    rows, idx = study.probes(None, None, [42, 43], actions)
    assert len(rows) == 4
    for m, a in actions.items():
        np.testing.assert_array_equal(rows[idx[m]], np.column_stack([[42, 43], a]))


def test_bank_is_ordered():
    manifest = {"actions": ["noop", "extend", "switch"], "bank": [0, 5, 12]}
    study.require_bank(manifest, (0, 5, 12))
    with pytest.raises(ValueError):
        study.require_bank(manifest, (0, 12, 5))


@pytest.mark.skipif(not Path(".cache/cf/RoboGauge").is_dir(), reason="assets")
@pytest.mark.parametrize("c", [0, 1])
def test_subset_noop_tail_with_induced_history(c):
    bank = (0, 4, 12)
    job = (0, "force", 65, 7, c, bank)
    a = study.decision((job, -1))
    b = study.decision((job, 1))
    np.testing.assert_array_equal(b["x"][:4, 7], np.full(4, -1.3, "f"))
    np.testing.assert_array_equal(b["x"][4:, 7], 0)
    np.testing.assert_array_equal(a["full"][1], b["full"][0])
    sim = screen.simulator(c)
    sim.reset("force", 65, screen.key(0, "force", 7))
    sim.run(85)
    sim.run(105, 4)
    rev, _ = screen.branches(sim, 105, bank[::-1])
    np.testing.assert_array_equal(rev[::-1], b["full"])


@pytest.mark.skipif(not Path(".cache/cf/RoboGauge").is_dir(), reason="assets")
def test_induced_state_with_nominal_tail_and_passive_failure():
    # Diagnostic key 7, outside the scheduled split namespace.
    bank = (0, 1, 5)
    job = (0, "impulse", 22, 7, 0, bank)
    a = study.decision((job, -1))
    b = study.decision((job, 1))
    assert not np.array_equal(a["x"], b["x"])
    np.testing.assert_array_equal(a["full"][1], b["full"][0])
    s = screen.simulator(0)
    s.reset("sham", 0, 7)
    s.run(50)
    s.data.qpos[2] = 0.14
    s.run(51)
    assert s.metrics()["fall"] == 50
    assert not s.data.ctrl.any()
    energy = s.metrics()["energy"]
    s.run(60)
    assert s.metrics()["energy"] == energy
    assert s.data.time == pytest.approx(1.2)
