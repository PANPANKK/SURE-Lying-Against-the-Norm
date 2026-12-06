from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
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
    stage_thresholds: list[float] | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def predict_labels(
        self, scores: np.ndarray, active_experts: np.ndarray
    ) -> np.ndarray:
        if self.stage_thresholds is None:
            return (scores >= self.decision_threshold).astype(np.int64)
        predictions = np.zeros(scores.shape[0], dtype=np.int64)
        for stage, threshold in zip(self.stages, self.stage_thresholds):
            mask = active_experts == len(stage)
            predictions[mask] = (scores[mask] >= threshold).astype(np.int64)
        return predictions


def _calibrate_stage_thresholds(
    labels: np.ndarray,
    scores: np.ndarray,
    active_experts: np.ndarray,
    stages: list[list[int]],
    center_threshold: float,
) -> list[float]:
    """Calibrate per-stage thresholds on a local validation grid around the shared threshold."""
    grid = tuple(
        float(np.clip(round(center_threshold + offset, 4), 0.01, 0.99))
        for offset in (-0.05, 0.0, 0.05)
    )
    stage_sizes = [len(stage) for stage in stages]
    best_key = (-np.inf, -np.inf, -np.inf, -np.inf)
    best_combo = [center_threshold] * len(stages)
    for combo in itertools.product(grid, repeat=len(stages)):
        preds = np.zeros(labels.shape[0], dtype=np.int64)
        for size, thr in zip(stage_sizes, combo):
            mask = active_experts == size
            preds[mask] = (scores[mask] >= thr).astype(np.int64)
        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, zero_division=0)
        key = (
            0.5 * (acc + f1),
            acc,
            f1,
            -sum(abs(thr - center_threshold) for thr in combo),
        )
        if key > best_key:
            best_key = key
            best_combo = [float(value) for value in combo]
    return best_combo


def calibrate_cascade(
    labels: np.ndarray,
    expert_scores: np.ndarray,
    stages: list[list[int]],
    continuation_rates: list[float],
    entropy_epsilon: float,
    threshold_mode: str | float,
    use_stage_thresholds: bool = False,
) -> CascadeCalibration:
    score_tensor = torch.as_tensor(expert_scores, dtype=torch.float32)
    dense_scores = entropy_fusion(score_tensor[:, stages[-1]], entropy_epsilon).numpy()
    if threshold_mode == "validation":
        decision_threshold = select_decision_threshold(labels, dense_scores)
    else:
        decision_threshold = float(threshold_mode)

    pending = np.ones(labels.shape[0], dtype=bool)
    thresholds: list[float] = []
    val_final_scores = np.zeros(labels.shape[0], dtype=np.float64)
    val_active = np.zeros(labels.shape[0], dtype=np.int64)

    for stage, rate in zip(stages[:-1], continuation_rates):
        stage_scores = entropy_fusion(
            score_tensor[pending][:, stage], entropy_epsilon
        ).numpy()
        distances = np.abs(stage_scores - decision_threshold)
        threshold = float(np.quantile(distances, rate))
        thresholds.append(threshold)
        pending_indices = np.flatnonzero(pending)
        continuing = distances <= threshold
        exiting_indices = pending_indices[~continuing]
        val_final_scores[exiting_indices] = stage_scores[~continuing]
        val_active[exiting_indices] = len(stage)
        next_pending = np.zeros_like(pending)
        next_pending[pending_indices[continuing]] = True
        pending = next_pending

    if pending.any():
        val_final_scores[pending] = dense_scores[pending]
        val_active[pending] = len(stages[-1])

    stage_thresholds = None
    if use_stage_thresholds:
        stage_thresholds = _calibrate_stage_thresholds(
            labels=labels,
            scores=val_final_scores,
            active_experts=val_active,
            stages=stages,
            center_threshold=decision_threshold,
        )

    return CascadeCalibration(
        decision_threshold=decision_threshold,
        continuation_thresholds=thresholds,
        continuation_rates=[float(value) for value in continuation_rates],
        stages=stages,
        entropy_epsilon=entropy_epsilon,
        stage_thresholds=stage_thresholds,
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
