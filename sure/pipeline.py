from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .cascade import AdaptiveCascade, CascadeCalibration, calibrate_cascade
from .data import (
    FeatureDataset,
    collate_features,
    compute_global_stats,
    compute_subject_stats,
    load_manifest,
    select_split,
)
from .engine import evaluate_cascade, save_json, score_expert, set_seed, train_expert
from .metrics import classification_metrics_from_predictions
from .model import SparseEvidenceExpert


def build_model(config: dict[str, Any], expert: dict[str, Any]) -> SparseEvidenceExpert:
    return SparseEvidenceExpert(
        input_dim=int(config["data"]["input_dim"]),
        projection_dim=int(config["model"]["projection_dim"]),
        dropout=float(config["model"]["dropout"]),
        sparse_ratio=float(expert["sparse_ratio"]),
    )


def prepare_data(
    config: dict[str, Any],
    manifest_path: str | Path,
) -> dict[str, FeatureDataset]:
    samples = load_manifest(manifest_path)
    subject_config = config["data"]["subject_z"]
    mode = str(
        subject_config.get(
            "mode", "subject_z" if subject_config.get("enabled", True) else "none"
        )
    ).lower()
    stats = None
    missing_subject = str(subject_config.get("missing_subject", "error"))
    sigma_min = float(subject_config.get("sigma_min", 1e-3))

    if mode == "subject_z":
        stats = compute_subject_stats(
            samples=samples,
            input_dim=int(config["data"]["input_dim"]),
            max_references=int(subject_config["max_references"]),
            sigma_min=sigma_min,
            sigma_floor_fraction=float(subject_config["sigma_floor_fraction"]),
            reference_swap=bool(subject_config.get("reference_swap", False)),
        )
    elif mode == "global_z":
        stats = compute_global_stats(
            samples=samples,
            input_dim=int(config["data"]["input_dim"]),
            sigma_min=sigma_min,
        )
        missing_subject = "global"
    elif mode not in {"within_video_z", "none"}:
        raise ValueError(f"Unsupported normalization mode: {mode}")

    datasets: dict[str, FeatureDataset] = {}
    for split in ("train", "validation", "test"):
        datasets[split] = FeatureDataset(
            samples=select_split(samples, split),
            input_dim=int(config["data"]["input_dim"]),
            subject_z_enabled=(mode != "none"),
            subject_stats=stats,
            missing_subject=missing_subject,
            norm_mode=mode,
            sigma_min=sigma_min,
        )
    return datasets


def make_loader(
    dataset: FeatureDataset,
    config: dict[str, Any],
    shuffle: bool,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=shuffle,
        num_workers=int(config["training"]["num_workers"]),
        collate_fn=collate_features,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )


def train_pipeline(
    config: dict[str, Any],
    manifest_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    seed = int(config["seed"])
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = prepare_data(config, manifest_path)

    validation_loader = make_loader(datasets["validation"], config, False, seed)
    test_loader = make_loader(datasets["test"], config, False, seed)
    train_labels = np.asarray(
        [sample.label for sample in datasets["train"].samples], dtype=np.int64
    )

    models: list[SparseEvidenceExpert] = []
    expert_summaries: list[dict[str, Any]] = []
    validation_score_columns: list[np.ndarray] = []
    validation_labels: np.ndarray | None = None

    for expert_index, expert_config in enumerate(config["experts"]):
        expert_seed = seed
        set_seed(expert_seed)
        train_loader = make_loader(
            datasets["train"], config, True, expert_seed
        )
        model = build_model(config, expert_config).to(device)
        checkpoint_path = output_path / "checkpoints" / f"expert_{expert_index + 1}.pt"
        summary = train_expert(
            model=model,
            train_loader=train_loader,
            validation_loader=validation_loader,
            expert_config=expert_config,
            training_config=config["training"],
            train_labels=train_labels,
            device=device,
            checkpoint_path=checkpoint_path,
        )
        labels, scores, sample_ids = score_expert(model, validation_loader, device)
        if validation_labels is None:
            validation_labels = labels
        elif not np.array_equal(validation_labels, labels):
            raise RuntimeError("Validation sample order changed between experts.")
        validation_score_columns.append(scores)
        summary["name"] = expert_config["name"]
        expert_summaries.append(summary)
        models.append(model)

    if validation_labels is None:
        raise RuntimeError("No validation predictions were generated.")
    validation_scores = np.column_stack(validation_score_columns)
    inference = config["inference"]
    calibration = calibrate_cascade(
        labels=validation_labels,
        expert_scores=validation_scores,
        stages=inference["stages"],
        continuation_rates=inference["continuation_rates"],
        entropy_epsilon=float(inference["entropy_epsilon"]),
        threshold_mode=inference["decision_threshold"],
        use_stage_thresholds=bool(inference.get("stage_thresholds", False)),
    )
    save_json(output_path / "calibration.json", calibration.to_dict())

    cascade = AdaptiveCascade(models, calibration).to(device)
    labels, scores, active_experts, test_ids = evaluate_cascade(
        cascade, test_loader, device
    )
    predictions = calibration.predict_labels(scores, active_experts)
    metrics = classification_metrics_from_predictions(
        labels,
        scores,
        predictions,
        calibration.stage_thresholds
        if calibration.stage_thresholds is not None
        else calibration.decision_threshold,
    )
    metrics["average_active_experts"] = float(active_experts.mean())
    metrics["num_test_samples"] = int(labels.size)
    summary = {
        "seed": seed,
        "device": device.type,
        "expert_summaries": expert_summaries,
        "calibration": calibration.to_dict(),
        "test_metrics": metrics,
    }
    save_json(output_path / "summary.json", summary)
    save_json(
        output_path / "test_predictions.json",
        [
            {
                "sample_id": sample_id,
                "label": int(label),
                "score": float(score),
                "active_experts": int(count),
            }
            for sample_id, label, score, count in zip(
                test_ids, labels, scores, active_experts
            )
        ],
    )
    save_json(
        output_path / "resolved_config.json",
        config,
    )
    return summary


def load_run(
    config: dict[str, Any],
    run_dir: str | Path,
    device: torch.device,
) -> tuple[list[SparseEvidenceExpert], CascadeCalibration]:
    run_path = Path(run_dir)
    models: list[SparseEvidenceExpert] = []
    for expert_index, expert_config in enumerate(config["experts"]):
        model = build_model(config, expert_config).to(device)
        checkpoint = torch.load(
            run_path / "checkpoints" / f"expert_{expert_index + 1}.pt",
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        models.append(model)
    with (run_path / "calibration.json").open("r", encoding="utf-8") as handle:
        calibration = CascadeCalibration(**json.load(handle))
    return models, calibration
