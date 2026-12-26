"""Interrupt after an optimizer checkpoint and confirm exact continuation."""

import json
from pathlib import Path

import pytest
import torch

from liteworld.models import train


def test_interrupted_training(tmp_path, monkeypatch):
    cfg = json.loads(Path("configs/experiment.json").read_text())
    cfg.update(epochs=3, batch=10)
    torch.manual_seed(7)
    data = (
        torch.randn(31, 9),
        torch.randn(31, 10, 48),
        torch.randn(31, 6, 3),
        torch.randn(31, 6, 9),
    )
    monkeypatch.chdir(tmp_path)
    Path("results").mkdir()
    train.fit("continuous", "ctx0", cfg, data, data)
    save = train.atomic_save

    def interrupt(payload, path):
        save(payload, path)
        if path.name.endswith(".last.pt") and payload["epoch"] == 1:
            raise InterruptedError

    monkeypatch.setattr(train, "atomic_save", interrupt)
    with pytest.raises(InterruptedError):
        train.fit("resumed", "ctx0", cfg, data, data)
    monkeypatch.setattr(train, "atomic_save", save)
    train.fit("resumed", "ctx0", cfg, data, data)
    a, b = [
        torch.load(f"runs/{stage}/ctx0.last.pt", weights_only=True)
        for stage in ("continuous", "resumed")
    ]
    assert a["logs"] == b["logs"]
    for name, tensor in a["state"].items():
        assert torch.equal(tensor, b["state"][name])
