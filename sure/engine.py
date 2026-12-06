from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .cascade import AdaptiveCascade
from .losses import expert_loss
from .metrics import classification_metrics, select_decision_threshold


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)


@torch.no_grad()
def score_expert(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    model.eval()
    labels: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    sample_ids: list[str] = []
    for batch in loader:
        features = batch["features"].to(device)
        mask = batch["mask"].to(device)
        logits = model(features, mask)["video_logits"]
        scores.append(logits.sigmoid().cpu().numpy())
        labels.append(batch["labels"].numpy())
        sample_ids.extend(batch["sample_ids"])
    return np.concatenate(labels), np.concatenate(scores), sample_ids


def train_expert(
    model: torch.nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    expert_config: dict[str, Any],
    training_config: dict[str, Any],
    train_labels: np.ndarray,
    device: torch.device,
    checkpoint_path: Path,
) -> dict[str, Any]:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_config["learning_rate"]),
        weight_decay=float(training_config["weight_decay"]),
    )
    pos_weight = None
    if expert_config["class_balanced"]:
        positives = max(1, int((train_labels == 1).sum()))
        negatives = max(1, int((train_labels == 0).sum()))
        pos_weight = torch.tensor(negatives / positives, device=device)

    best_auc = -float("inf")
    best_f1 = -float("inf")
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, int(training_config["epochs"]) + 1):
        model.train()
        epoch_losses: list[float] = []
        for batch in train_loader:
            features = batch["features"].to(device)
            mask = batch["mask"].to(device)
            labels = batch["labels"].to(device)
            logits = model(features, mask)["video_logits"]
            loss, _ = expert_loss(
                logits=logits,
                labels=labels,
                pos_weight=pos_weight,
                margin_weight=float(expert_config["margin_weight"]),
                ranking_weight=float(expert_config["ranking_weight"]),
                truthful_margin=float(training_config["truthful_logit_margin"]),
                deceptive_margin=float(training_config["deceptive_logit_margin"]),
                ranking_margin=float(training_config["ranking_margin"]),
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach()))

        validation_labels, validation_scores, _ = score_expert(
            model, validation_loader, device
        )
        threshold = select_decision_threshold(validation_labels, validation_scores)
        metrics = classification_metrics(
            validation_labels, validation_scores, threshold
        )
        history.append(
            {
                "epoch": epoch,
                "loss": float(np.mean(epoch_losses)),
                "validation_acc": metrics["acc"],
                "validation_f1": metrics["f1"],
                "validation_auc": metrics["auc"],
            }
        )
        improved = (metrics["auc"], metrics["f1"]) > (best_auc, best_f1)
        if improved:
            best_auc = metrics["auc"]
            best_f1 = metrics["f1"]
            epochs_without_improvement = 0
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "expert": expert_config,
                    "best_epoch": epoch,
                    "validation_metrics": metrics,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
        patience = training_config.get("patience")
        if patience is not None and int(patience) > 0 and epochs_without_improvement >= int(patience):
            break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    return {
        "best_epoch": checkpoint["best_epoch"],
        "validation_metrics": checkpoint["validation_metrics"],
        "history": history,
    }


@torch.no_grad()
def evaluate_cascade(
    cascade: AdaptiveCascade,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    cascade.eval()
    labels: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    active_experts: list[np.ndarray] = []
    sample_ids: list[str] = []
    for batch in loader:
        result = cascade(
            batch["features"].to(device),
            batch["mask"].to(device),
        )
        labels.append(batch["labels"].numpy())
        scores.append(result["scores"].cpu().numpy())
        active_experts.append(result["active_experts"].cpu().numpy())
        sample_ids.extend(batch["sample_ids"])
    return (
        np.concatenate(labels),
        np.concatenate(scores),
        np.concatenate(active_experts),
        sample_ids,
    )

