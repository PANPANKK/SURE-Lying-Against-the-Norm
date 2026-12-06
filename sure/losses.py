from __future__ import annotations

import torch
from torch import nn


def pairwise_ranking_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    deceptive = logits[labels > 0.5]
    truthful = logits[labels <= 0.5]
    if deceptive.numel() == 0 or truthful.numel() == 0:
        return logits.sum() * 0.0
    pairwise = deceptive[:, None] - truthful[None, :]
    return torch.relu(margin - pairwise).mean()


def logit_margin_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    truthful_margin: float,
    deceptive_margin: float,
) -> torch.Tensor:
    truthful_loss = torch.relu(logits + truthful_margin)
    deceptive_loss = torch.relu(deceptive_margin - logits)
    return torch.where(labels > 0.5, deceptive_loss, truthful_loss).mean()


def expert_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    pos_weight: torch.Tensor | None,
    margin_weight: float,
    ranking_weight: float,
    truthful_margin: float,
    deceptive_margin: float,
    ranking_margin: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    bce = nn.functional.binary_cross_entropy_with_logits(
        logits,
        labels,
        pos_weight=pos_weight,
    )
    margin = logit_margin_loss(
        logits,
        labels,
        truthful_margin=truthful_margin,
        deceptive_margin=deceptive_margin,
    )
    ranking = pairwise_ranking_loss(logits, labels, ranking_margin)
    total = bce + margin_weight * margin + ranking_weight * ranking
    return total, {
        "bce": float(bce.detach()),
        "margin": float(margin.detach()),
        "ranking": float(ranking.detach()),
    }

