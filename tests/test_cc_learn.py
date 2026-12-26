"""Synthetic CPU contracts only. No optimizer steps or study data."""

import json

import numpy as np
import pytest
import torch

from liteworld.cc import learn


@pytest.fixture(autouse=True)
def seeded_initialization():
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(11)
        yield


@pytest.mark.parametrize("kind", learn.KINDS)
def test_heads_and_checkpoint(kind, tmp_path):
    model = learn._Model(kind, 4)
    model.mu.copy_(torch.linspace(-2, 2, 45))
    model.sd.fill_(1.2)
    x = np.random.default_rng(1).normal(size=(2, 10, 45))
    c = np.array([0, 1])
    score = learn.predict(model, x, c)
    assert score.shape == (2, 4) and score.dtype == np.float32
    assert np.isfinite(score).all()
    if kind == "risk":
        assert ((score > 0) & (score < 1)).all()
    else:
        assert (score[:, 0] == 0).all()
    swapped = learn.predict(model, x, 1 - c)
    if kind == "standard":
        np.testing.assert_array_equal(score, swapped)
    else:
        assert not np.allclose(score, swapped)

    path = tmp_path / "nested" / "predictor.pt"
    learn.save(model, path)
    restored = learn.load(path)
    assert restored.kind == kind and not restored.training
    np.testing.assert_array_equal(learn.predict(restored, x, c), score)
    assert learn.predict(restored, x[:0], c[:0]).shape == (0, 4)


def test_inference_uses_only_the_rows_own_history_and_frozen_statistics():
    model = learn._Model("direct", 3)
    x = np.zeros((1025, 10, 45))
    c = np.zeros(len(x), dtype=int)
    first = learn.predict(model, x[:1], c[:1])
    x[1:-1] = 10
    c[1:-1] = 1
    scores = learn.predict(model, x, c)
    np.testing.assert_allclose(scores[[0, -1]], first.repeat(2, axis=0), atol=1e-6)
    with pytest.raises(ValueError, match="x"):
        learn.predict(model, x[:1, :-1], c[:1])
    with pytest.raises(ValueError, match="controller"):
        learn.predict(model, x[:1], [2])


def test_single_controller_mask_survives_transfer_checkpoint(tmp_path):
    model = learn._Model("direct", 3)
    model.use_id.zero_()
    path = tmp_path / "source.pt"
    learn.save(model, path)
    restored = learn.load(path)
    x = np.ones((1, 10, 45))
    np.testing.assert_array_equal(learn.predict(restored, x, [0]), learn.predict(restored, x, [1]))


def test_matched_shuffles_do_not_depend_on_architecture_or_global_rng():
    indices = list(learn._batches(257, 11, 5, "cpu"))
    assert list(map(len, indices)) == [86, 86, 85, 86, 86]
    assert torch.cat(indices[:3]).sort().values.tolist() == list(range(257))
    learn._Model("gru", 4)
    repeated = list(learn._batches(257, 11, 5, "cpu"))
    torch.testing.assert_close(indices, repeated)
    assert not torch.equal(indices[0], indices[3])
    assert not torch.equal(indices[0], next(learn._batches(257, 29, 5, "cpu")))


@pytest.mark.parametrize("kind", ["direct", "quantile", "rank", "gru"])
def test_paired_losses_ignore_row_offsets_and_success_labels(kind):
    model = learn._Model(kind, 3)
    y = torch.tensor([[0.5, 0.25, 1.0], [-0.25, 0.0, 0.5]])
    z = model(torch.randn(2, 10, 45), torch.tensor([0.0, 1.0]))
    loss = model.loss(z, y, torch.zeros_like(y))
    shifted = model.loss(z, y + torch.tensor([[1.0], [-1.0]]), torch.ones_like(y))
    torch.testing.assert_close(shifted, loss)
    assert torch.isfinite(torch.autograd.grad(loss, z)[0]).all()
    if kind in ("direct", "gru"):
        assert model.loss(y[:, 1:] - y[:, :1], y, None) == 0


def test_ranking_prefers_correct_order_and_anchors_scale_even_on_ties():
    model = learn._Model("rank", 3)
    y = torch.tensor([[0.0, 0.1, 0.2]])
    correct = torch.tensor([[0.2, 0.3]])
    reversed_pair = torch.tensor([[0.2, 0.1]])
    # Equal squared errors and different order between the two interventions.
    assert model.loss(correct, y, None) < model.loss(reversed_pair, y, None)
    tied = torch.zeros_like(y)
    assert model.loss(correct, tied, None) == correct.square().mean()
    assert model.loss(correct * 10, y, None) > model.loss(correct, y, None)


def test_quantiles_use_asymmetric_pinball_and_midpoint_mean():
    model = learn._Model("quantile", 2)
    z = torch.zeros(1, 1, 11, requires_grad=True)
    loss = model.loss(z, torch.tensor([[0.25, 1.25]]), None)
    torch.testing.assert_close(loss, torch.tensor(0.5))
    grad = torch.autograd.grad(loss, z)[0]
    assert (grad.diff() < 0).all()
    torch.testing.assert_close(model.scores(grad), torch.tensor([[0.0, -0.5 / 11]]))


def test_absolute_return_and_sustained_failure_are_distinct_targets():
    standard = learn._Model("standard", 3)
    risk = learn._Model("risk", 3)
    y = torch.tensor([[0.25, 0.75, 0.0]])
    assert standard.loss(y, y, None) == 0
    assert standard.loss(y, y + 1, None) == 1
    torch.testing.assert_close(standard.scores(y), torch.tensor([[0.0, 0.5, -0.25]]))
    success = torch.tensor([[1.0, 1.0, 0.0]])
    logits = torch.tensor([[-4.0, -1.0, 3.0]])
    assert risk.loss(logits, y, success) < risk.loss(-logits, y, success)
    assert risk.loss(logits, y, success) == risk.loss(logits, y + 1, success)
    torch.testing.assert_close(risk.scores(logits), logits.sigmoid())


def test_calibration_counts_one_risk_filtered_choice_per_state():
    scores = np.tile([0.0, 0.25, 0.8, 0.01], (40, 1))
    scores[20:, 1] = 0.05
    risk = np.tile([0.7, 0.4, 0.6, 0.2], (40, 1))
    y = np.tile([0.4, 0.7, 1.0, 0.8], (40, 1))
    y[20:, 1] = 0.1
    params = learn.calibrate(scores, risk, y)
    params = json.loads(json.dumps(params, allow_nan=False))
    assert params["margin"] == 0.2
    row = next(r for r in params["grid"] if r["margin"] == params["margin"])
    assert row["selected"] == 20
    assert row["mean"] == pytest.approx(0.15)
    assert row["se"] == pytest.approx(0.15 / np.sqrt(39))
    np.testing.assert_array_equal(learn.choose(scores, risk, params), [1] * 20 + [0] * 20)
    # Neither an infeasible winner nor a lower-scored feasible action supplies a label.
    y[:, 2:] = -0.2
    assert learn.calibrate(scores, risk, y) == params

    scores = np.array([[0, 0.6, 0.3], [0, 0.6, 0.3], [0, 0.2, 0.2], [0, 0.3, 0.3]])
    risk = np.array([[0.9, 0.6, 0.5], [0.1, 0.2, 0.4], [0.2, 0.1, 0.1], [0.2, 0.2, 0.2]])
    with pytest.raises(ValueError, match="Action count"):
        learn.choose(scores, risk, params)
    scores = np.pad(scores, ((0, 0), (0, 1)))
    risk = np.pad(risk, ((0, 0), (0, 1)))
    # Absolute cap, relative cap, equality at the margin, then a tie between proposals.
    np.testing.assert_array_equal(learn.choose(scores, risk, params), [2, 0, 0, 1])


@pytest.mark.parametrize("n", [0, 1, 15, 32])
def test_insufficient_selected_states_abstain_even_with_many_actions(n):
    scores = np.ones((n, 50))
    scores[:, 0] = 0
    scores[15:] = 0
    risk = np.zeros_like(scores)
    params = learn.calibrate(scores, risk, scores)
    json.dumps(params, allow_nan=False)
    assert params["margin"] is None
    assert not learn.choose(scores, risk, params).any()


def test_empirical_uncertainty_can_reject_positive_sample_gain():
    scores = np.tile([0.0, 0.6], (16, 1))
    risk = np.full_like(scores, 0.5)
    y = np.array([[0, 1]] * 9 + [[1, 0]] * 7)
    params = learn.calibrate(scores, risk, y)
    assert params["grid"][-1]["mean"] > 0 > params["grid"][-1]["adjusted"]
    assert params["margin"] is None
    assert learn.calibrate(scores, risk, scores)["margin"] is not None
    assert learn.calibrate(scores, risk, -scores)["margin"] is None


def test_zero_margin_requires_a_strict_gain_and_keeps_noop_feasible():
    scores = np.tile([0.0, 0.01], (16, 1))
    params = learn.calibrate(scores, np.zeros_like(scores), scores)
    assert params["margin"] == 0.0
    scores = np.array([[0, 0.01], [0, 0], [0, -0.1], [0, 0.5]])
    risk = np.array([[0.3, 0.3], [0.8, 0.1], [0.8, 0.1], [0.8, 0.7]])
    actions = learn.choose(scores, risk, params)
    assert actions.dtype.kind == "i"
    np.testing.assert_array_equal(actions, [1, 0, 0, 0])


def test_calibration_rejects_misalignment_and_invalid_predictions():
    scores = np.array([[0.0, 0.4]])
    with pytest.raises(ValueError, match="aligned"):
        learn.calibrate(scores, scores, scores.T)
    with pytest.raises(ValueError, match="zero"):
        learn.calibrate(scores + 1, scores, scores)
    with pytest.raises(ValueError, match="probabilities"):
        learn.calibrate(scores, [[0.0, np.nan]], scores)
