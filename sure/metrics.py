from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score


def select_decision_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], scores)))
    best_threshold = 0.5
    best_key = (-np.inf, -np.inf)
    for threshold in candidates:
        predictions = (scores >= threshold).astype(np.int64)
        key = (
            balanced_accuracy_score(labels, predictions),
            f1_score(labels, predictions, zero_division=0),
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
    auc = float("nan")
    if np.unique(labels).size == 2:
        auc = roc_auc_score(labels, scores)
    return {
        "acc": 100.0 * accuracy_score(labels, predictions),
        "f1": 100.0 * f1_score(labels, predictions, zero_division=0),
        "auc": 100.0 * auc,
        "threshold": threshold,
    }

