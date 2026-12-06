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



def test_stage_specific_thresholds_calibration() -> None:
    labels = np.asarray([0, 0, 0, 1, 1, 1])
    scores = np.asarray(
        [
            [0.05, 0.10, 0.10, 0.15],
            [0.45, 0.42, 0.40, 0.40],
            [0.48, 0.49, 0.46, 0.44],
            [0.52, 0.55, 0.58, 0.60],
            [0.56, 0.60, 0.65, 0.62],
            [0.95, 0.90, 0.92, 0.88],
        ]
    )
    calibration = calibrate_cascade(
        labels,
        scores,
        stages=[[0], [0, 1], [0, 1, 2, 3]],
        continuation_rates=[0.67, 0.50],
        entropy_epsilon=1e-8,
        threshold_mode=0.5,
        use_stage_thresholds=True,
    )
    assert calibration.stage_thresholds is not None
    assert len(calibration.stage_thresholds) == 3
    preds = calibration.predict_labels(
        scores=np.asarray([0.1, 0.45, 0.9]),
        active_experts=np.asarray([1, 2, 4]),
    )
    assert preds.tolist() == [0, 0, 1]
