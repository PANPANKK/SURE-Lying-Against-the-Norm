from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from .metrics import select_decision_threshold


def binary_entropy(probabilities: torch.Tensor, epsilon: float) -> torch.Tensor:
    probabilities = probabilities.clamp(epsilon, 1.0 - epsilon)
    return -(
        probabilities * probabilities.log()
        + (1.0 - probabilities) * (1.0 - probabilities).log()
    )


def entropy_fusion(probabilities: torch.Tensor, epsilon: float) -> torch.Tensor:
    entropies = binary_entropy(probabilities, epsilon)
    weights = entropies.clamp_min(epsilon).reciprocal()
    weights = weights / weights.sum(dim=1, keepdim=True)
    return (weights * probabilities).sum(dim=1)


@dataclass
class CascadeCalibration:
    decision_threshold: float
    continuation_thresholds: list[float]
    continuation_rates: list[float]
    stages: list[list[int]]
    entropy_epsilon: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def calibrate_cascade(
    labels: np.ndarray,
    expert_scores: np.ndarray,
    stages: list[list[int]],
    continuation_rates: list[float],
    entropy_epsilon: float,
    threshold_mode: str | float,
) -> CascadeCalibration:
    score_tensor = torch.as_tensor(expert_scores, dtype=torch.float32)
    dense_scores = entropy_fusion(score_tensor[:, stages[-1]], entropy_epsilon).numpy()
    if threshold_mode == "validation":
        decision_threshold = select_decision_threshold(labels, dense_scores)
    else:
        decision_threshold = float(threshold_mode)

    pending = np.ones(labels.shape[0], dtype=bool)
    thresholds: list[float] = []
    for stage, rate in zip(stages[:-1], continuation_rates):
        stage_scores = entropy_fusion(
            score_tensor[pending][:, stage], entropy_epsilon
        ).numpy()
        distances = np.abs(stage_scores - decision_threshold)
        threshold = float(np.quantile(distances, rate))
        thresholds.append(threshold)
        pending_indices = np.flatnonzero(pending)
        next_pending = np.zeros_like(pending)
        next_pending[pending_indices[distances <= threshold]] = True
        pending = next_pending
    return CascadeCalibration(
        decision_threshold=decision_threshold,
        continuation_thresholds=thresholds,
        continuation_rates=[float(value) for value in continuation_rates],
        stages=stages,
        entropy_epsilon=entropy_epsilon,
    )


class AdaptiveCascade(nn.Module):
    def __init__(
        self,
        experts: list[nn.Module],
        calibration: CascadeCalibration,
    ) -> None:
        super().__init__()
        self.experts = nn.ModuleList(experts)
        self.calibration = calibration

    @torch.no_grad()
    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        batch_size = features.shape[0]
        final_scores = torch.zeros(batch_size, device=features.device)
        active_counts = torch.zeros(batch_size, dtype=torch.long, device=features.device)
        pending = torch.ones(batch_size, dtype=torch.bool, device=features.device)
        probabilities: dict[int, torch.Tensor] = {}
        previously_active: set[int] = set()

        for stage_index, stage in enumerate(self.calibration.stages):
            pending_indices = pending.nonzero(as_tuple=False).flatten()
            if pending_indices.numel() == 0:
                break
            for expert_index in stage:
                if expert_index in previously_active:
                    continue
                logits = self.experts[expert_index](
                    features[pending_indices], mask[pending_indices]
                )["video_logits"]
                if expert_index not in probabilities:
                    probabilities[expert_index] = torch.full(
                        (batch_size,), float("nan"), device=features.device
                    )
                probabilities[expert_index][pending_indices] = logits.sigmoid()
            previously_active.update(stage)
            stage_probabilities = torch.stack(
                [probabilities[index][pending_indices] for index in stage], dim=1
            )
            fused = entropy_fusion(
                stage_probabilities, self.calibration.entropy_epsilon
            )
            active_counts[pending_indices] = len(stage)

            if stage_index == len(self.calibration.stages) - 1:
                final_scores[pending_indices] = fused
                pending[pending_indices] = False
                continue

            distances = (fused - self.calibration.decision_threshold).abs()
            continue_mask = (
                distances
                <= self.calibration.continuation_thresholds[stage_index]
            )
            exiting = pending_indices[~continue_mask]
            final_scores[exiting] = fused[~continue_mask]
            pending[exiting] = False

        return {"scores": final_scores, "active_experts": active_counts}

