import numpy as np
import torch

from sure.cascade import calibrate_cascade, entropy_fusion


def test_entropy_fusion_prefers_confident_expert() -> None:
    probabilities = torch.tensor([[0.95, 0.55]])
    fused = entropy_fusion(probabilities, 1e-6)
    assert 0.55 < fused.item() < 0.95
    assert fused.item() > probabilities.mean().item()


def test_calibration_uses_requested_continuation_rates() -> None:
    labels = np.asarray([0, 0, 1, 1])
    scores = np.asarray(
        [
            [0.1, 0.2, 0.2, 0.3],
            [0.4, 0.3, 0.4, 0.4],
            [0.6, 0.7, 0.6, 0.6],
            [0.9, 0.8, 0.8, 0.7],
        ]
    )
    calibration = calibrate_cascade(
        labels,
        scores,
        stages=[[0], [0, 1], [0, 1, 2, 3]],
        continuation_rates=[0.5, 0.5],
        entropy_epsilon=1e-6,
        threshold_mode=0.5,
    )
    assert len(calibration.continuation_thresholds) == 2
    assert calibration.decision_threshold == 0.5

