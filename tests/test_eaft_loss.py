"""Tests for EAFT and EAFT^2 loss and train.py config validation."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from rls_razor.eaft_loss import eaft_loss
from train import build_config


def _base_sft_params() -> dict:
    return {
        "method": "sft",
        "task": "bird",
        "model_name": "Qwen/Qwen3-4B-Thinking-2507",
        "dtype": "bfloat16",
        "train_data": "data/bird/train_data",
        "seed": 42,
        "bf16": False,
        "use_cpu": True,
        "use_liger_kernel": False,
        "loss_type": "nll",
    }


def test_eaft_loss_power_one_and_two():
    torch.manual_seed(0)
    logits = torch.randn(2, 6, 32, requires_grad=True)
    labels = torch.tensor([[-100, -100, 3, 5, 7, 1], [-100, 2, 4, 6, 8, -100]])
    outputs = SimpleNamespace(logits=logits)

    loss_p1 = eaft_loss(outputs, labels, k=8, power=1.0)
    loss_p2 = eaft_loss(outputs, labels, k=8, power=2.0)

    # Manual reference calculation
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid = shift_labels.ne(-100)
    tok_logits = shift_logits[valid].float()
    tok_labels = shift_labels[valid]
    ce = F.cross_entropy(tok_logits, tok_labels, reduction="none")
    topk = tok_logits.topk(8, dim=-1).values.log_softmax(dim=-1)
    w = (-(topk.exp() * topk).sum(dim=-1) / math.log(8)).detach()

    expected_p1 = (ce * w).mean()
    expected_p2 = (ce * (w**2)).mean()

    assert torch.allclose(loss_p1, expected_p1, atol=1e-6)
    assert torch.allclose(loss_p2, expected_p2, atol=1e-6)
    assert loss_p2.item() <= loss_p1.item()


def test_eaft_loss_invalid_power_raises():
    logits = torch.randn(1, 4, 16)
    labels = torch.tensor([[-100, 1, 2, 3]])
    with pytest.raises(ValueError, match="power"):
        eaft_loss(SimpleNamespace(logits=logits), labels, k=4, power=0.0)


def test_build_config_eaft_power_validation(tmp_path):
    params = _base_sft_params()
    params["eaft_k"] = 20
    params["eaft_power"] = 2.0
    *_, eaft_k, eaft_power = build_config(params, str(tmp_path))
    assert eaft_k == 20
    assert eaft_power == 2.0

    bad = _base_sft_params()
    bad["eaft_power"] = 2.0
    with pytest.raises(SystemExit, match="eaft_power requires eaft_k"):
        build_config(bad, str(tmp_path))

    bad_val = _base_sft_params()
    bad_val["eaft_k"] = 20
    bad_val["eaft_power"] = -1.0
    with pytest.raises(SystemExit, match="eaft_power must be a positive"):
        build_config(bad_val, str(tmp_path))
