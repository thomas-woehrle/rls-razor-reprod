"""Entropy-Adaptive Fine-Tuning loss (Diao et al., 2026, arXiv:2601.02151).

Each supervised token's cross-entropy is scaled by the entropy of its
renormalized top-k next-token distribution, divided by ln(k). The weight lies
in [0, 1]: near 0 when the model is confident, near 1 when it is uncertain.
It is detached, so it gates the cross-entropy gradient and is not a target.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def eaft_loss(
    outputs,
    labels: torch.Tensor,
    num_items_in_batch: int | torch.Tensor | None = None,
    *,
    k: int = 20,
    power: float = 1.0,
) -> torch.Tensor:
    """Per-token cross-entropy scaled by the normalized top-k entropy raised to ``power``.

    ``k`` is the paper's 20. ``power=1.0`` is standard EAFT; ``power=2.0`` is
    EAFT^2 (squaring the normalized entropy weight). ``num_items_in_batch``
    counts supervised tokens across the whole gradient-accumulation step, which
    is what ``Trainer`` passes; without it the loss is averaged over this
    micro-batch.

    The model must return logits. Liger's fused loss skips them during
    training, so this runs with ``use_liger_kernel`` off.
    """
    if outputs.logits is None:
        raise RuntimeError(
            "EAFT needs per-token logits. Set use_liger_kernel: false; "
            "Liger skips the logits during training."
        )
    if k < 2:
        raise ValueError(f"eaft top-k must be at least 2, got {k}")
    if power <= 0:
        raise ValueError(f"eaft power must be positive, got {power}")

    # Position t predicts token t + 1. Prompt and padding labels are -100.
    shift_logits = outputs.logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid = shift_labels.ne(-100)
    token_logits = shift_logits[valid].float()
    token_labels = shift_labels[valid]

    if num_items_in_batch is None:
        num_items_in_batch = token_labels.numel()
    # handle the case where all tokens are masked, ie non valid
    if token_labels.numel() == 0:
        return shift_logits.sum() * 0.0

    per_token = F.cross_entropy(token_logits, token_labels, reduction="none")
    topk_logits = token_logits.topk(k, dim=-1, sorted=False).values
    log_probs = topk_logits.log_softmax(dim=-1)
    # Detach: the entropy gates the update, and training does not target it.
    weight = (-(log_probs.exp() * log_probs).sum(dim=-1) / math.log(k)).clamp(min=0.0).detach()
    if power != 1.0:
        weight = weight.pow(power)
    return (per_token * weight).sum() / num_items_in_batch
