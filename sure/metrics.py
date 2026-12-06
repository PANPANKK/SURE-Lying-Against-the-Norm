from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def select_decision_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Select the decision threshold maximizing validation J = (ACC + F1) / 2."""
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], scores)))
    best_threshold = 0.5
    best_key = (-np.inf, -np.inf, -np.inf, -np.inf)
    for threshold in candidates:
        predictions = (scores >= threshold).astype(np.int64)
        acc = accuracy_score(labels, predictions)
        f1 = f1_score(labels, predictions, zero_division=0)
        key = (
            0.5 * (acc + f1),
            acc,
            f1,
            -abs(float(threshold) - 0.5),
        )
        if key > best_key:
            best_key = key
            best_threshold = float(threshold)
    return best_threshold


def classification_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    predictions = (scores >= threshold).astype(np.int64)
    return classification_metrics_from_predictions(labels, scores, predictions, threshold)


def classification_metrics_from_predictions(
    labels: np.ndarray,
    scores: np.ndarray,
    predictions: np.ndarray,
    threshold: float | list[float],
) -> dict[str, float]:
    auc = float("nan")
    if np.unique(labels).size == 2:
        auc = roc_auc_score(labels, scores)
    result: dict[str, float] = {
        "acc": 100.0 * accuracy_score(labels, predictions),
        "f1": 100.0 * f1_score(labels, predictions, zero_division=0),
        "auc": 100.0 * auc,
    }
    if isinstance(threshold, list):
        for idx, val in enumerate(threshold, start=1):
            result[f"stage{idx}_threshold"] = float(val)
    else:
        result["threshold"] = float(threshold)
    return result
