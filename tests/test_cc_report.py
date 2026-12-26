import numpy as np
import pytest

from liteworld.cc import report


def test_two_decision_accounting():
    a = dict(
        key=np.array([42, 43]),
        c=np.zeros(2),
        kind=np.array(["force", "force"]),
        early=np.zeros(2, bool),
        full=np.zeros((2, 3, 8)),
    )
    a["full"][:, 1, 4] = [0.1, 0.2]
    b = {k: v.copy() for k, v in a.items()}
    b["roll"] = np.ones(2, int)
    b["full"][:, 0] = a["full"][:, 1]
    b["full"][:, 2, 4] = [0.08, 0.27]
    actions = [[1, 2, 0], [1, 0, 1]]
    d = report.outcomes(a, b, actions)
    np.testing.assert_allclose(d["gain2"], [-0.02, 0])
    np.testing.assert_allclose(d["regret2"], [0.02, 0.07])
    assert report.basic(d)["false_rate"] == pytest.approx(1 / 3)
    assert report.basic(d)["missed_rate"] == pytest.approx(1 / 3)
    assert report.allocation(a, d) == pytest.approx(0.15)
    b["full"][1, 0, 4] += 0.1
    with pytest.raises(AssertionError):
        report.outcomes(a, b, actions)


def test_sham_one_harm_fails():
    n = 160
    d = dict(
        key=np.repeat(np.arange(n), 6),
        kind=np.repeat("sham", n * 6),
        c=np.tile([0, 1], 3 * n),
        lost=np.zeros(n * 6, bool),
    )
    for k in ("dsuccess", "dreturn", "dsurvival", "derror", "dtilt", "denergy"):
        d[k] = np.zeros(n * 6)
    id_rows = {**d, "dsuccess": np.ones(n * 6) * 0.06}
    assert report.verdict(id_rows, d)["passed"]
    d["lost"][:6] = True
    result = report.verdict(id_rows, d)
    assert result["harms"] == 1 and not result["passed"]
