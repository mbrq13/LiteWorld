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
