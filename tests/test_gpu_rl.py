import pytest
import torch

from liteworld.gpu_rl.env import Env, frozen, infer, weights
from liteworld.gpu_rl.ppo import PPO, clipped, gae, logprob


def test_boundary():
    r = torch.ones(3)
    f = torch.tensor([False, False, True])
    t = torch.tensor([False, True, False])
    adv, ret = gae(r, torch.zeros(3), torch.full((3,), 2.0), f, t, 1.0, 1.0)
    assert ret.tolist() == adv.tolist() == [6, 3, 1]


def test_ppo():
    assert clipped(torch.tensor([2.0, 0.5]), torch.tensor([1.0, -1.0])).item() == pytest.approx(
        -0.2
    )
    z = torch.randn(4, 12)
    d = torch.distributions
    normal = d.Normal(torch.zeros_like(z), torch.ones_like(z))
    dist = d.TransformedDistribution(normal, [d.TanhTransform()])
    torch.testing.assert_close(
        logprob(normal.mean, normal.stddev, z), dist.log_prob(z.tanh()).sum(1)
    )
    assert weights(torch.tensor([0.0, 0.5, 1.0])).argmax() == 1


@pytest.mark.parametrize("name", ["moe", "cts"])
def test_frozen(name):
    a = frozen(name, "cpu")
    h = torch.zeros(3, 5, 45)
    for _ in range(6):
        x = torch.randn(3, 45)
        y, h = infer(a, x, h, name == "moe")
        ref = a(x[1:2])
        torch.testing.assert_close(
            y[1], (ref[0] if name == "moe" else ref)[0], atol=2e-5, rtol=1e-4
        )


def test_partial():
    torch.set_num_threads(1)
    e = Env(4, "native")
    p = PPO()
    b, f, _ = p.collect(e, 8)
    state = [x.clone() for x in e.fields]
    e.reset(torch.tensor([True, False, False, True]))
    for x, y in zip(e.fields, state):
        assert torch.equal(x[1:3], y[1:3])
    assert not e.h[0].any()
    old = [x[-1].weight.clone() for x in (p.actor, p.critic)]
    p.update(b, f, torch.optim.Adam(p.parameters()))
    assert all((x[-1].weight != y).any() for x, y in zip((p.actor, p.critic), old))
    assert all(x.grad is None for x in e.actor.parameters())


def test_monitor(tmp_path, monkeypatch):
    import sys
    import time

    from liteworld.gpu_rl import monitor

    monkeypatch.setattr(monitor, "ROOT", tmp_path)
    monkeypatch.setattr(monitor, "telemetry", lambda: {})

    def run(code):
        return monitor.run_child([sys.executable, "-c", code], tmp_path, time.time() + 10, {}, 0.1)

    assert run("raise SystemExit(3)") == "FAILED"
    assert run("raise RuntimeError('CUDA out of memory')") == "OOM"
    assert (
        run(f"""import os
from pathlib import Path
from liteworld.campaign.watchdog import proc,persist
persist(Path('{tmp_path}/progress.json'),dict(process=proc(os.getpid()),state='COMPLETED'))""")
        == "COMPLETED"
    )
    assert monitor.classify(None, {"state": "COMPILING"}, 450, "") == "COMPILING"
    assert monitor.classify(None, {}, 450, "") == "STALLED"
