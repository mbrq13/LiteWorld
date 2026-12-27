import numpy as np

from liteworld.cc.effects import timing


def test_first_failure_partition():
    trials = np.zeros((10, 8))
    trials[:, 5] = [0, 75, 76, 84, 85, 104, 105, 184, -1, -1]
    trials[:, 6] = 76
    trials[8:, 1] = 1
    trials[9, 0] = 1
    assert timing(trials) == dict(
        before_onset=2,
        onset_to_84=2,
        tick_85_to_104=2,
        from_105=2,
        survived_missed=1,
        success=1,
    )


def test_available_saves_use_reachable_same_state_outcomes():
    from liteworld.cc.opportunity import partition

    y = np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0], [1, 0, 0], [0, 0, 0]])
    assert partition(y, np.array([0, 1, 2, 2, 1])) == dict(
        n=5,
        available=3,
        saved=1,
        skipped=1,
        unsuccessful_action=1,
        lost=1,
        no_success_in_bank=1,
    )


def test_stages_of_abstention():
    from liteworld.cc.attrition import trace

    y = np.array([[0, 1]] * 4 + [[1, 0]])
    scores = np.array([[0, -1], [0, 1], [0, 0.2], [0, 0.5], [0, 0.2]])
    risk = np.array([[0.9, 0.4], [0.9, 0.6], [0.9, 0.2], [0.9, 0.4], [0.6, 0.4]])
    rule = dict(risk_cap=0.5, actions=2, margin=0.2)
    out = trace(y, scores, risk, rule, np.array([0, 0, 0, 1, 0]))
    assert out["no_positive_score"] == out["risk_blocks_all_positive"] == out["below_margin"] == 1
    assert out["raw_saved"] == 3 and out["feasible_saved"] == 2 and out["saved"] == 1
    assert out["feasible_lost"] == 1 and out["lost"] == 0


def test_rollin_has_no_key_and_checks_all_lengths(tmp_path, monkeypatch):
    import pytest

    from liteworld.cc import film

    monkeypatch.setattr(film, "DATA", tmp_path)
    path = tmp_path / "rollin"
    path.mkdir()
    (path / "manifest.json").write_text('{"n": 2}')
    data = dict(c=[0, 1], x=np.zeros((2, 10, 45)), early=[False, False], steps=[850, 850])
    np.savez(path / "000000.npz", **data)
    assert film.load_data("rollin")["c"].tolist() == [0, 1]
    data["early"] = [False]
    np.savez(path / "000000.npz", **data)
    with pytest.raises(ValueError, match="Incomplete"):
        film.load_data("rollin")
    path.rename(tmp_path / "id1")
    with pytest.raises(ValueError, match="Missing"):
        film.load_data("id1")
