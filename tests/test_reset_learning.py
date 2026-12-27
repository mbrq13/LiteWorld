import numpy as np
import pytest
import torch

from liteworld.reset_learning.acquisition import ReplayPool, acquire
from liteworld.reset_learning.collect import pack, unpack
from liteworld.reset_learning.sim import DURATIONS, END, ResetSim, matched, residual_loss, scenario


def test_schedules_and_no_privileged_history():
    specs = [scenario(211000000 + i, "stress") for i in range(18)]
    assert {len(s.joints) for s in specs} == {6, 12}
    assert len({s.shape for s in [scenario(211000000 + i, "stress") for i in range(27)]}) == 3
    for spec in specs:
        assert residual_loss(spec, spec.onset - 1) == 0
        assert residual_loss(spec, spec.onset) == spec.loss
        assert residual_loss(spec, spec.restore_at + 40) == pytest.approx(
            spec.loss * (1 - spec.restored)
        )


@pytest.mark.parametrize("controller", ["cts", "moe"])
def test_serialized_reset_matches_uninterrupted_rollout(controller):
    torch.set_num_threads(1)
    sim = ResetSim(controller)
    spec = scenario(211000007, "stress")
    snapshots = {}

    def save(stage, snap, contacts):
        snapshots[stage] = unpack(pack(snap, contacts), controller)

    record = matched(sim, spec, save)
    assert np.shape(record["history"]) == (3, 10, 45)
    assert len(snapshots) == 3
    for duration, expected in zip(DURATIONS, record["outcomes"]):
        sim.configure(spec)
        sim.run(spec.start)
        sim.arm(duration)
        sim.run(END)
        assert sim.outcome() == expected
    sim.restore(snapshots["15"])
    sim.release()
    sim.run(END)
    assert sim.outcome() == record["outcomes"][1]


def test_acquisition_buys_whole_scenarios_and_queries_once():
    rows = []
    for key in range(12):
        for policy in ("cts", "moe"):
            rows.append(
                {
                    "key": key,
                    "policy": policy,
                    "history": np.ones((3, 10, 45)) * key,
                    "eligible": [True, True, True],
                    "scenario": {"start": 70},
                    "outcomes": [{"success": key % 2}] * 4,
                    "physical_steps": 4000,
                }
            )
    pool = ReplayPool(rows)
    batches = acquire(pool, "sensitivity", 11, 8, batch=4)
    keys = np.concatenate([p.selected for p in batches])
    assert len(set(keys)) == 8 and sum(p.steps for p in batches) == 8 * 2 * 3000
    assert all(np.all(p.probabilities > 0) for p in batches)
    with pytest.raises(ValueError, match="only be queried once"):
        pool.purchase(keys[:1], [1.0])
