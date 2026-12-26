"""Synthetic matched tables only. No rollouts, fitted models or study data."""

import json
import math

import numpy as np
import pytest

from liteworld.cc import stats

SUCCESS, SURVIVAL, ERROR, ENERGY, UTILITY, FALL, ONSET, TILT = range(8)


def validation():
    """Half of each cell tracks, everyone survives, all alternatives pay their cost."""
    n = 576
    keys = np.array([3_000_000 + 10_000 * (i // 96) + (i // 2) % 48 for i in range(n)])
    full = np.zeros((n, 13, 8))
    full[:, :, SUCCESS] = (keys % 10_000 >= 24)[:, None]
    full[:, :, SURVIVAL] = 1
    full[:, :, ERROR] = np.where(full[:, :, SUCCESS], 0.1, 0.4)
    full[:, :, ENERGY] = 200 + np.arange(13)
    full[:, :, UTILITY] = full[:, :, SUCCESS] + 0.25 - 0.1 * full[:, :, ERROR]
    full[:, 1:, UTILITY] -= 0.02
    full[:, :, FALL] = -1
    full[:, :, ONSET] = (75 + keys % 5)[:, None]
    full[:, :, TILT] = 0.3
    return dict(
        key=keys,
        c=np.arange(n) % 2,
        kind=np.repeat(stats._KINDS, 96),
        level=np.ones(n),
        early=np.zeros(n, bool),
        x=np.zeros((n, 10, 45), np.float32),
        steps=np.full(n, 13850),
        full=full,
        short=full.copy(),
    )


def save(d, mask, action, endpoint="full"):
    m = d[endpoint]
    m[mask, action, SUCCESS] = 1
    m[mask, action, ERROR] = 0.1
    m[mask, action, UTILITY] = 1.22 if action else 1.24


def early(d, mask):
    d["early"][mask] = True
    for m in (d["short"], d["full"]):
        m[mask, :, FALL] = 74
        m[mask, :, SUCCESS] = m[mask, :, SURVIVAL] = 0
        m[mask, :, UTILITY] = -0.2
        # Even spurious positive utility differences at unreachable probes must be ignored.
        m[mask, 1:, UTILITY] += 0.01


def passing():
    d = validation()
    i, cts = d["key"] % 10_000, d["c"] == 0
    save(d, (i < 8) & cts, 1)
    save(d, i < 2, 5)
    save(d, (i >= 6) & (i < 11) & cts, 9)
    return d


def all_passing():
    """Include a broad union and different short choices for profiling."""
    d = passing()
    i = d["key"] % 10_000
    for j, action in enumerate((2, 5, 10, 12)):
        mask = (i >= 2 * j) & (i < 2 * j + 5)
        save(d, mask, action)
        save(d, mask & (d["c"] == 1), action, "short")
    return d


def test_locked_manifest_matches_screen():
    from liteworld.cc import screen

    assert stats._FIELDS == screen.FIELDS
    assert stats._KINDS == screen.KINDS
    assert stats._BASES == screen.BASES
    assert stats._ACTIONS == screen.ACTIONS
    assert tuple(stats._LIBRARIES) == tuple(dict.fromkeys(screen.GROUPS[1:]))
    for name, actions in stats._LIBRARIES.items():
        assert actions == tuple(a for a, g in zip(screen.ACTIONS, screen.GROUPS) if g == name)
    d = validation()
    jobs = screen.jobs(3, {k: [1] for k in screen.KINDS}, 48, screen.ALL)
    np.testing.assert_array_equal(d["key"], [screen.key(s, k, i) for s, k, _, i, _, _ in jobs])
    np.testing.assert_array_equal(d["c"], [j[4] for j in jobs])


def test_paired_key_clusters_equal_families_and_reproducible_percentiles():
    # Key 1 has three repeated measurements, key 2 has one. Family b has one key.
    values = [1, 2, 3, 6, 10, 12]
    keys = [1, 1, 1, 2, 3, 3]
    kinds = ["a", "a", "a", "a", "b", "b"]
    out = stats.paired(values, keys, kinds)
    assert out == dict(mean=7.5, lo=6.5, hi=8.5, upper95=8.5)
    assert out == stats.paired(values[::-1], keys[::-1], kinds[::-1])
    assert out == stats.paired(values, np.array(keys, object), np.array(kinds, object))
    assert out == stats.paired([2, 6, 11], [1, 2, 3], ["a", "a", "b"])
    assert stats.paired([-1, 1], ["x", "x"], ["sham"] * 2) == dict(mean=0, lo=0, hi=0, upper95=0)


def test_paired_matches_direct_stratified_draws_and_upper_tail():
    values = np.arange(23, dtype=float) ** 2
    rng = np.random.default_rng(9401)
    sample = sum(rng.choice(v, (10000, len(v))).mean(1) for v in (values[:9], values[9:])) / 2
    out = stats.paired(values, np.arange(23), ["a"] * 9 + ["b"] * 14)
    assert out["mean"] == pytest.approx((values[:9].mean() + values[9:].mean()) / 2)
    np.testing.assert_allclose(
        [out["lo"], out["hi"], out["upper95"]], np.percentile(sample, [2.5, 97.5, 95])
    )
    assert out["upper95"] < out["hi"]


@pytest.mark.parametrize(
    "values,keys,kinds",
    [
        ([], [], []),
        ([[0]], [1], ["a"]),
        ([1, 2], [1], ["a", "a"]),
        ([1, 2], [1, 1], ["a", "b"]),
        ([np.inf], [1], ["a"]),
        ([np.nan], [1], ["a"]),
        ([0], [np.nan], ["a"]),
        ([0], [0], [1]),
    ],
)
def test_paired_rejects_misalignment(values, keys, kinds):
    with pytest.raises(ValueError):
        stats.paired(values, keys, kinds)


def test_harm_upper_inverts_exact_binomial_cdf():
    assert stats.harm_upper(0, 160) == pytest.approx(1 - 0.05 ** (1 / 160))
    assert stats.harm_upper(0, 149) < 0.02 < stats.harm_upper(0, 148)
    assert stats.harm_upper(160, 160) == 1.0
    for h, n in [(1, 2), (1, 160), (40, 160), (159, 160)]:
        p = stats.harm_upper(np.int64(h), n)
        assert sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(h + 1)) == (
            pytest.approx(0.05, abs=1e-12)
        )


@pytest.mark.parametrize("h,n", [(0, 0), (-1, 1), (2, 1), (0.5, 1), (True, 1)])
def test_harm_upper_rejects_invalid_key_counts(h, n):
    with pytest.raises(ValueError):
        stats.harm_upper(h, n)


def test_independent_libraries_overlap_union_and_paired_controllers():
    d = passing()
    order = np.random.default_rng(47).permutation(len(d["key"]))
    result = stats.authority({k: v[order] for k, v in d.items()})
    assert result == json.loads(json.dumps(result, allow_nan=False))
    assert result["passed"] is True and result["keys"] == 288
    assert result["qualifying"] == ["command", "feedback"]
    assert result["bank"] == [0, 1, 2, 3, 4, 9, 10, 11]
    assert result["overlap"]["command"] == dict(command=48, joint=12, feedback=12, switch=0)
    assert result["saved_by_any"] == 78
    assert result["union"]["pooled"]["saved"] == 66
    assert result["frozen"]["by_kind"]["impulse"]["mean"]["success"] == 0.5
    command = result["libraries"]["command"]
    assert command["by_controller"]["cts"]["gain"]["success"]["mean"] == pytest.approx(1 / 6)
    assert command["by_controller"]["moe"]["gain"]["success"]["hi"] == 0
    assert command["by_kind"]["force"]["saved"] == 8
    assert command["cells"]["support"]["cts"]["n"] == 48
    assert command["pooled"]["gain"]["success"] == stats.paired(
        d["full"][:, 1, SUCCESS] - d["full"][:, 0, SUCCESS], d["key"], d["kind"]
    )
    assert command["pooled"]["gain"]["utility"]["lo"] > 0
    assert command["pooled"]["gain"]["energy"]["mean"] == pytest.approx(48 / 576)
    assert command["pooled"]["gain"]["tilt"]["mean"] == 0
    assert command["pooled"]["gain"]["error"]["mean"] == pytest.approx(-0.3 * 48 / 576)
    assert command["pooled"]["gain"]["survival"]["mean"] == 0
    assert result["libraries"]["joint"]["pooled"]["gain"]["utility"]["lo"] > 0
    assert not result["libraries"]["joint"]["passed"]


def test_all_libraries_pass_in_original_order_without_mutation():
    d = all_passing()
    for arr in d.values():
        arr.flags.writeable = False
    result = stats.authority(d)
    assert result["bank"] == list(range(13))
    assert result["union"]["pooled"]["saved"] == result["saved_by_any"]
    assert result["union"]["pooled"]["horizon"]["regret"]["mean"] > 0


def test_gate_uses_all_keys_and_forces_early_abstention_for_every_control():
    d = validation()
    early(d, slice(30, 54))
    save(d, slice(28), 1)
    save(d, slice(29), 12)
    r = stats.authority(d)
    assert r["passed"] and r["bank"] == [0, 12]
    assert r["union"] is None
    frozen = r["frozen"]["pooled"]
    assert frozen["n"] == 576 and frozen["reachable"] == 552
    assert frozen["early"] == frozen["before_onset"] == 24
    command = r["libraries"]["command"]
    pooled = command["pooled"]
    assert pooled["gain"]["success"]["mean"] == pytest.approx(28 / 576)
    assert pooled["conditional_gain"]["success"] == pytest.approx(28 / 552)
    assert pooled["conditional_gain"]["success"] > 0.05 and not command["passed"]
    assert pooled["gain"]["utility"]["mean"] == pytest.approx(28 * 1.01 / 576)
    assert pooled["action_counts"] == [524, 28, 0, 0, 0]
    assert pooled["intervention_rate"] == pytest.approx(28 / 552)
    assert pooled["horizon"]["ranking"]["n"] == 552
    assert pooled["horizon"]["regret"]["mean"] == pytest.approx(28 * 1.01 / 576)
    assert command["controls"]["fixed_gain"]["stop"]["utility"] == pytest.approx(
        (28 * 1.01 - 524 * 0.02) / 576
    )
    assert r["libraries"]["switch"]["pooled"]["saved"] == 29


def test_discrimination_requires_two_balanced_families_even_with_libraries_passing():
    d = validation()
    # Only impulse remains in band. Nominal survival alone is insufficient.
    d["full"][96:, 0, SUCCESS] = 0
    d["full"][96:, 0, UTILITY] = 0.21
    save(d, slice(40), 12)
    r = stats.authority(d)
    assert r["discrimination"] == dict(passed=False, in_band=["impulse"], early=0.0)
    assert r["libraries"]["switch"]["passed"]
    assert not r["passed"] and r["bank"] == [0]


@pytest.mark.parametrize("n,passed", [(57, True), (58, False)])
def test_pooled_early_gate_and_undefined_reachable_means(n, passed):
    d = validation()
    early(d, np.arange(0, 2 * n, 2))
    save(d, slice(192, 232), 1)
    r = stats.authority(d)
    json.dumps(r, allow_nan=False)
    assert r["passed"] is passed and r["discrimination"]["passed"] is passed
    assert r["bank"] == ([0, 1, 2, 3, 4] if passed else [0])
    cell = r["libraries"]["command"]["cells"]["impulse"]["cts"]
    assert cell["reachable"] == cell["interventions"] == 0
    assert cell["conditional"] is cell["conditional_gain"] is None
    assert cell["intervention_rate"] is cell["horizon"]["ranking"]["tau_b"] is None
    assert cell["horizon"]["conditional_regret"] is None
    assert r["frozen"]["cells"]["impulse"]["cts"]["conditional"] is None
    assert cell["gain"]["utility"]["hi"] == 0


def test_no_library_passes_on_survival_only_and_ties_favor_abstention():
    d = validation()
    # A late fall avoided by switching, without reaching sustained tracking.
    d["full"][:40, 0, FALL] = 150
    d["full"][:40, 0, SURVIVAL] = 0
    d["full"][:40, 0, UTILITY] = -0.2
    for m in (d["full"], d["short"]):
        m[:, 1:5, UTILITY] = m[:, :1, UTILITY]
    r = stats.authority(d)
    assert r["discrimination"]["passed"] and not r["passed"] and r["bank"] == [0]
    assert r["frozen"]["pooled"]["after_decision"] == 40
    switch = r["libraries"]["switch"]["pooled"]
    assert switch["gain"]["utility"]["lo"] > 0
    assert switch["gain"]["survival"]["mean"] == pytest.approx(40 / 576)
    assert switch["saved"] == 0
    command = r["libraries"]["command"]["pooled"]
    assert command["interventions"] == 0
    rank = command["horizon"]["ranking"]
    assert rank["tied_both"] == 576 * 10
    assert rank["full_top_ties"] == rank["short_top_ties"] == 576
    assert rank["tau_b"] is rank["strict_agreement"] is None


def test_short_horizon_ties_reversals_and_long_regret():
    d = validation()
    # Switch versus nominal: reversed twice, tied only at short, only at full, and at both.
    save(d, [0, 2], 12)
    save(d, [1, 3], 12, "short")
    d["short"][[2, 4], 12, UTILITY] = d["short"][[2, 4], 0, UTILITY]
    d["full"][[3, 4], 12, UTILITY] = d["full"][[3, 4], 0, UTILITY]
    result = stats.authority(d)["libraries"]["switch"]["pooled"]
    h = result["horizon"]
    rank = h["ranking"]
    assert rank["concordant"] == 571 and rank["reversed"] == 2
    assert rank["tied_short_only"] == rank["tied_full_only"] == rank["tied_both"] == 1
    assert rank["strict_agreement"] == pytest.approx(571 / 573)
    assert rank["tau_b"] == pytest.approx(569 / 574)
    assert rank["winner_changed"] == 4 and h["suboptimal"] == 3
    assert rank["winner_changed_rate"] == pytest.approx(4 / 576)
    assert h["suboptimal_rate"] == pytest.approx(3 / 576)
    assert h["regret"]["mean"] == pytest.approx((2 * 1.01 + 0.02) / 576)
    assert h["full_gain_of_short_choice"]["mean"] == pytest.approx(-0.02 / 576)
    assert h["short_gain"]["mean"] == pytest.approx(2 * 1.01 / 576)


def test_frequency_matched_and_best_fixed_condition_on_controller():
    d = passing()
    # Only CTS benefits from stop. Nominal wins ties, then the first intervention.
    save(d, (d["key"] % 10_000 < 8) & (d["c"] == 0), 2)
    report = stats.authority(d)["libraries"]["command"]
    assert report["pooled"]["action_counts"] == [528, 48, 0, 0, 0]
    controls = report["controls"]
    assert controls["best_action"] == controls["by_controller"]["cts"]["best_action"] == 1
    assert controls["by_controller"]["moe"]["best_action"] == 0
    cts_gain = (1.01 - 5 * 0.02) / 6
    assert controls["best_per_controller_gain"]["utility"] == pytest.approx(cts_gain / 2)
    assert controls["frequency_matched_gain"]["utility"] == pytest.approx(cts_gain / 12)
    assert controls["frequency_matched_gain"]["success"] == pytest.approx(1 / 72)


@pytest.mark.parametrize(
    "field,index,value",
    [
        ("key", 0, 2_000_000),
        ("key", 0, 3_000_001),
        ("kind", 0, "force"),
        ("c", 0, 1),
        ("level", 1, 0.2),
        ("early", 1, True),
        ("steps", 1, 1850),
        ("x", (1, -1, 6), 1.3),
        ("short", (0, 1, ONSET), 79),
        ("full", (0, 0, ONSET), 79),
        ("short", (0, 12, FALL), 100),
        ("full", (0, 11, FALL), 185),
        ("full", (0, 1, SUCCESS), 0.5),
        ("full", (0, 2, SURVIVAL), 0),
        ("full", (1, 1, UTILITY), np.nan),
    ],
)
def test_invalid_validation_rows_cannot_authorize(field, index, value):
    d = validation()
    d[field][index] = value
    with pytest.raises(ValueError):
        stats.authority(d)


def test_complete_validation_manifest_and_action_shape_required():
    d = validation()
    with pytest.raises(ValueError, match="complete"):
        stats.authority({k: v[:-2] for k, v in d.items()})
    for name in ("short", "full"):
        for broken in (d[name][:, :-1], d[name][:, :, :-1]):
            with pytest.raises(ValueError, match=name):
                stats.authority({**d, name: broken})
    del d["short"]
    with pytest.raises(ValueError, match="short"):
        stats.authority(d)
