import numpy as np
import pytest
import torch

from liteworld.controllers.base import HOME, LIMIT, observation
from liteworld.env.go2 import Go2


@pytest.fixture(scope="module")
def sim():
    torch.set_num_threads(1)
    return Go2()


def test_policy_contract(sim):
    s = sim.reset()
    assert s.shape == (9,)
    q = np.r_[np.zeros(7), HOME + np.arange(12)]
    x = observation(q, np.arange(18), np.eye(3), np.array([1, 0.5, -0.8]), np.arange(12) + 3)
    assert x.dtype == np.float32 and x.shape == (45,)
    np.testing.assert_allclose(x[:9], [0.75, 1, 1.25, 0, 0, -1, 2, 1, -0.2])
    np.testing.assert_allclose(x[9:21], np.arange(12))
    np.testing.assert_allclose(x[21:33], 0.05 * np.arange(6, 18))
    np.testing.assert_equal(x[33:], np.arange(12) + 3)
    assert sim.actor.history.shape == (1, 5, 45)
    np.testing.assert_allclose(sim.bound, np.tile([23.7, 23.7, 35.55], 4))
    with pytest.raises(ValueError):
        sim.step(LIMIT + 1)


def test_repeat_reset_and_tracking(sim):
    def trial():
        sim.reset()
        return np.stack([sim.step(np.array([1.0, 0, 0]))[0] for _ in range(20)])

    a = trial()
    sim.reset((0.5, 2, 1.1, 0.8, 0.08))
    b = trial()
    np.testing.assert_array_equal(a, b)
    assert b[8:, 0].mean() > 0.75 and not sim.fallen()
    assert sim.d.time == pytest.approx(2.4)


@pytest.mark.parametrize("slope", [-0.1, 0.1])
def test_compiled_plane_and_contact(sim, slope):
    sim.reset((0.8, 0, 1, 1, slope))
    for _ in range(30):
        state, actions, torque = sim.step(np.array([1.0, 0, 0]))
        assert actions.shape == (5, 12) and (abs(torque) <= sim.bound + 1e-5).all()
    assert 0.27 < state[7] < 0.4 and sim.d.qpos[0] > 2
    assert np.sign(sim.d.qpos[2] - 0.35) == np.sign(slope)
    xyz = sim.d.qpos[:3].copy()
    sim.set_physics((0.3, 3, 1.2, 0.7, slope))
    np.testing.assert_array_equal(xyz, sim.d.qpos[:3])
    assert sim.m.body_mass[1] == pytest.approx(9.921)
    assert (sim.m.geom_friction[:, 0] == 0.3).all()
