"""Matched first-probe ablations for fixed libraries with no-op in column zero."""

import torch
from torch import nn
from torch.nn import functional as F

from liteworld.cc.learn import _batches

CONTEXTS = ("sensors", "identity", "behavior", "both")
OBJECTIVES = ("paired", "absolute", "risk", "utility")


class Selector(nn.Module):
    """Only the observed history and optional controller code enter action scores."""

    def __init__(self, actions, context, objective):
        super().__init__()
        if context not in CONTEXTS or objective not in OBJECTIVES or actions < 2:
            raise ValueError("Invalid context, objective or library size")
        self.context = context
        self.objective = objective
        self.register_buffer("mean", torch.zeros(45))
        self.register_buffer("scale", torch.ones(45))
        self.encoder = nn.GRU(46, 48, batch_first=True)
        self.head = nn.Sequential(nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, actions))
        self.motor = nn.Linear(48, 1)
        self.response = nn.Sequential(nn.Linear(60, 32), nn.SiLU(), nn.Linear(32, 12))

    def encode(self, x, c):
        x = ((x - self.mean) / self.scale).clamp(-6, 6)
        if self.context not in ("behavior", "both"):
            x = F.pad(x[..., :33], (0, 12))
        code = x.new_zeros(len(x), x.size(1), 1)
        if self.context in ("identity", "both"):
            code = code + (2 * c[:, None, None] - 1)
        return self.encoder(torch.cat((x, code), dim=-1))[0]

    def forward(self, x, c):
        """Larger scores favor action. First maximum breaks ties toward no-op."""
        z = self.head(self.encode(x, c)[:, -1])
        if self.objective in ("paired", "utility"):
            return F.pad(z[:, 1:], (1, 0))
        if self.objective == "risk":
            z = -z.sigmoid()
        return z - z[:, :1]

    def predict_response(self, h, x):
        # Frame t+1 stores u_t. No sensor from t+1 enters this prediction.
        u = ((x[:, 1:, 33:] - self.mean[33:]) / self.scale[33:]).clamp(-6, 6)
        return self.response(torch.cat((h[:, :-1], u), dim=-1))

    def loss(self, x, c, success, utility, auxiliary, motor):
        h = self.encode(x, c)
        z = self.head(h[:, -1])
        if self.objective == "risk":
            loss = F.binary_cross_entropy_with_logits(z, 1 - success)
        elif self.objective == "absolute":
            loss = F.mse_loss(z, success)
        else:
            y = utility if self.objective == "utility" else success
            loss = F.mse_loss(z[:, 1:], y[:, 1:] - y[:, :1])
        if auxiliary == "response":
            target = x[:, :, 21:33].diff(dim=1)
            loss = loss + F.mse_loss(self.predict_response(h, x), target)
        elif auxiliary == "motor":
            logits = self.motor(h[:, -1]).squeeze(-1)
            loss = loss + 0.1 * F.binary_cross_entropy_with_logits(logits, motor)
        return loss


def fit(
    x,
    c,
    success,
    utility,
    *,
    context,
    objective,
    seed,
    steps,
    auxiliary=None,
    motor=None,
    device="cpu",
):
    """Fit from CPU tensors. Motor-loss labels are optional training-only supervision."""
    if c.ndim != 1 or not len(c) or x.shape != (len(c), 10, 45) or not torch.isfinite(x).all():
        raise ValueError("Expected finite histories [N,10,45] and IDs [N]")
    if not ((c == 0) | (c == 1)).all():
        raise ValueError("Expected binary controller IDs")
    if context in ("identity", "both") and c.min() == c.max():
        raise ValueError("Controller identity needs both controllers in training")
    if success.ndim != 2 or success.shape != utility.shape or len(success) != len(c):
        raise ValueError("Unaligned branch targets")
    if not torch.isfinite(utility).all() or not ((success == 0) | (success == 1)).all():
        raise ValueError("Expected binary success and finite utility")
    if steps < 1 or auxiliary not in (None, "motor", "response"):
        raise ValueError("Invalid fit settings")
    if auxiliary == "motor" and (
        motor is None or motor.shape != c.shape or not ((motor == 0) | (motor == 1)).all()
    ):
        raise ValueError("One motor-loss indicator required per row")
    if auxiliary == "response" and context not in ("behavior", "both"):
        raise ValueError("Response prediction requires observed actions")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model = Selector(success.size(1), context, objective)
    scale, mean = torch.std_mean(x, dim=(0, 1), correction=0)
    model.mean.copy_(mean)
    model.scale.copy_(scale.clamp_min(0.03))
    model = model.to(device)
    x, c, success, utility = (tensor.to(device) for tensor in (x, c, success, utility))
    if motor is not None:
        motor = motor.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.004)
    for i in _batches(len(x), seed, steps, device):
        optimizer.zero_grad(set_to_none=True)
        labels = motor[i] if motor is not None else None
        loss = model.loss(x[i], c[i], success[i], utility[i], auxiliary, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
        optimizer.step()
    return model.cpu().eval()
