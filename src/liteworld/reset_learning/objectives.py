"""Binary recovery objectives for complete, live, matched branch rows.

Column zero in success and scores is no-op. Raw heads are flat, with no
metadata or observed baseline outcome needed for scoring. See ARCHITECTURES.md.

Check the four (no-op, alternative) classes in order, including harm's sign.

>>> y = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
>>> z = torch.eye(4) * 100
>>> loss(z, y, "joint").item()
0.0
>>> scores(z, "joint").round().tolist()
[[0.0, 0.0], [0.0, 1.0], [0.0, -1.0], [0.0, 0.0]]
>>> loss(scores(z, "joint")[:, 1:], y.bool(), "delta").item()
0.0

The conditional head integrates over baseline outcomes even at evaluation.

>>> q = torch.tensor([[.25, .8, .4, .2, .6]])  # q0, q(a|0), q(a|1)
>>> d = scores(q.logit(), "conditional")
>>> torch.testing.assert_close(d, torch.tensor([[0., .4, .2]]))
>>> m = torch.tensor([[.25, .65, .45]])
>>> torch.testing.assert_close(scores(m.logit(), "marginal"), d)
>>> y = torch.tensor([[1, 0, 1], [0, 1, 0]])
>>> for kind in ("delta", "joint", "marginal", "conditional"):
...     z = torch.zeros(2, width(kind, 3), requires_grad=True)
...     assert scores(z, kind).argmax(1).tolist() == [0, 0]
...     loss(z, y, kind).backward()
...     assert torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0
"""

import torch
from torch import Tensor
from torch.nn import functional as F


def width(kind: str, actions: int) -> int:
    """Number of output units for a bank of actions including no-op."""
    if actions < 2:
        raise ValueError("Expected no-op and at least one alternative")
    k = actions - 1
    if kind == "delta":
        return k
    if kind == "marginal":
        return actions
    if kind == "joint":
        return 4 * k
    if kind == "conditional":
        return 1 + 2 * k
    raise ValueError(f"Unknown objective {kind!r}")


def _check(raw: Tensor) -> None:
    if raw.ndim != 2 or not raw.numel() or not raw.is_floating_point():
        raise ValueError("Expected a nonempty floating point matrix of head outputs")
    if not torch.isfinite(raw).all():
        raise ValueError("Nonfinite head output")


def loss(raw: Tensor, success: Tensor, kind: str) -> Tensor:
    """Mean loss on complete binary rows [batch, actions] in locked bank order."""
    _check(raw)
    if success.ndim != 2 or raw.shape != (len(success), width(kind, success.size(1))):
        raise ValueError("Branch targets and head outputs do not align")
    if success.is_complex() or not ((success == 0) | (success == 1)).all():
        raise ValueError("Expected binary success for every branch")
    y = success.to(raw)
    baseline, other = y[:, :1], y[:, 1:]
    if kind == "delta":
        return F.mse_loss(raw, other - baseline)
    if kind == "marginal":
        return F.binary_cross_entropy_with_logits(raw, y)
    if kind == "joint":
        classes = (2 * baseline + other).long()
        return F.cross_entropy(raw.reshape(-1, 4), classes.flatten())
    # Conditional likelihood: count the shared baseline once per row.
    given_failure, given_success = raw[:, 1:].chunk(2, dim=1)
    observed = torch.where(baseline.bool(), given_success, given_failure)
    return F.binary_cross_entropy_with_logits(torch.cat((raw[:, :1], observed), dim=1), y)


def scores(raw: Tensor, kind: str) -> Tensor:
    """Estimated success differences [batch, actions]. First maximum favors no-op."""
    _check(raw)
    if kind == "delta":
        gain = raw
    elif kind == "marginal" and raw.size(1) >= 2:
        p = raw.sigmoid()
        gain = p[:, 1:] - p[:, :1]
    elif kind == "joint" and raw.size(1) % 4 == 0:
        p = raw.unflatten(1, (-1, 4)).softmax(dim=-1)
        gain = p[..., 1] - p[..., 2]
    elif kind == "conditional" and raw.size(1) >= 3 and raw.size(1) % 2 == 1:
        p = raw.sigmoid()
        base = p[:, :1]
        given_failure, given_success = p[:, 1:].chunk(2, dim=1)
        gain = (1 - base) * given_failure - base * (1 - given_success)
    else:
        raise ValueError(f"Invalid objective or output width for {kind!r}")
    return F.pad(gain, (1, 0))
