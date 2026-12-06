from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class Sample:
    sample_id: str
    subject_id: str
    label: int
    split: str
    feature_path: Path


@dataclass
class SubjectStats:
    means: dict[str, torch.Tensor]
    stds: dict[str, torch.Tensor]
    global_mean: torch.Tensor
    global_std: torch.Tensor


def load_manifest(path: str | Path) -> list[Sample]:
    manifest_path = Path(path).resolve()
    samples: list[Sample] = []
    seen: set[str] = set()
    valid_splits = {"reference", "train", "validation", "test"}
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(row["sample_id"])
            if sample_id in seen:
                raise ValueError(f"Duplicate sample_id at line {line_number}: {sample_id}")
            seen.add(sample_id)
            split = str(row["split"]).lower()
            if split not in valid_splits:
                raise ValueError(f"Invalid split at line {line_number}: {split}")
            label = int(row["label"])
            if label not in {0, 1}:
                raise ValueError(f"Labels must be 0 or 1 at line {line_number}.")
            if split == "reference" and label != 0:
                raise ValueError("Truthful reference rows must have label=0.")
            feature_path = Path(row["feature_path"])
            if not feature_path.is_absolute():
                feature_path = manifest_path.parent / feature_path
            samples.append(
                Sample(
                    sample_id=sample_id,
                    subject_id=str(row["subject_id"]),
                    label=label,
                    split=split,
                    feature_path=feature_path,
                )
            )
    if not samples:
        raise ValueError("The manifest is empty.")
    return samples


def load_features(path: Path) -> torch.Tensor:
    if path.suffix == ".npy":
        features = torch.from_numpy(np.load(path))
    else:
        value: Any = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(value, dict):
            if "features" not in value:
                raise KeyError(f"Feature dictionary has no 'features' key: {path}")
            value = value["features"]
        features = torch.as_tensor(value)
    features = features.float()
    if features.ndim != 2 or features.shape[0] == 0:
        raise ValueError(f"Expected non-empty [windows, dim] features: {path}")
    if not torch.isfinite(features).all():
        raise ValueError(f"Non-finite feature values: {path}")
    return features


def select_split(samples: Iterable[Sample], split: str) -> list[Sample]:
    selected = [sample for sample in samples if sample.split == split]
    if not selected:
        raise ValueError(f"No samples found for split '{split}'.")
    return selected


def compute_subject_stats(
    samples: list[Sample],
    input_dim: int,
    max_references: int,
    sigma_min: float,
    sigma_floor_fraction: float,
) -> SubjectStats:
    references_by_subject: dict[str, list[Sample]] = {}
    for sample in samples:
        if sample.split == "reference":
            references_by_subject.setdefault(sample.subject_id, []).append(sample)
    if not references_by_subject:
        raise ValueError("Subject-Z is enabled but no truthful references were provided.")

    all_reference_features: list[torch.Tensor] = []
    subject_features: dict[str, torch.Tensor] = {}
    for subject_id, references in references_by_subject.items():
        selected = sorted(references, key=lambda item: item.sample_id)[:max_references]
        features = torch.cat([load_features(item.feature_path) for item in selected], dim=0)
        if features.shape[1] != input_dim:
            raise ValueError(
                f"Feature dimension for {subject_id} is {features.shape[1]}, expected {input_dim}."
            )
        subject_features[subject_id] = features
        all_reference_features.append(features)

    global_features = torch.cat(all_reference_features, dim=0)
    global_mean = global_features.mean(dim=0)
    global_std = global_features.std(dim=0, unbiased=False).clamp_min(sigma_min)
    std_floor = (global_std * sigma_floor_fraction).clamp_min(sigma_min)

    means: dict[str, torch.Tensor] = {}
    stds: dict[str, torch.Tensor] = {}
    for subject_id, features in subject_features.items():
        means[subject_id] = features.mean(dim=0)
        subject_std = features.std(dim=0, unbiased=False)
        stds[subject_id] = torch.maximum(subject_std, std_floor)
    return SubjectStats(means, stds, global_mean, global_std)


def compute_global_stats(
    samples: list[Sample],
    input_dim: int,
    sigma_min: float,
) -> SubjectStats:
    """Compute population Global-Z statistics from truthful training samples."""
    truthful = [
        sample
        for sample in samples
        if sample.split in {"reference", "train"} and sample.label == 0
    ]
    if not truthful:
        raise ValueError("Global-Z requires at least one truthful training or reference sample.")
    features_list: list[torch.Tensor] = []
    for sample in truthful:
        feat = load_features(sample.feature_path)
        if feat.shape[1] != input_dim:
            raise ValueError(
                f"{sample.sample_id} has dimension {feat.shape[1]}, expected {input_dim}."
            )
        features_list.append(feat)
    global_features = torch.cat(features_list, dim=0)
    global_mean = global_features.mean(dim=0)
    global_std = global_features.std(dim=0, unbiased=False).clamp_min(sigma_min)
    return SubjectStats({}, {}, global_mean, global_std)


class FeatureDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        samples: list[Sample],
        input_dim: int,
        subject_z_enabled: bool,
        subject_stats: SubjectStats | None,
        missing_subject: str = "error",
    ) -> None:
        self.samples = samples
        self.input_dim = input_dim
        self.subject_z_enabled = subject_z_enabled
        self.subject_stats = subject_stats
        self.missing_subject = missing_subject

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        features = load_features(sample.feature_path)
        if features.shape[1] != self.input_dim:
            raise ValueError(
                f"{sample.sample_id} has dimension {features.shape[1]}, "
                f"expected {self.input_dim}."
            )
        if self.subject_z_enabled:
            if self.subject_stats is None:
                raise RuntimeError("Subject statistics have not been initialized.")
            if sample.subject_id in self.subject_stats.means:
                mean = self.subject_stats.means[sample.subject_id]
                std = self.subject_stats.stds[sample.subject_id]
            elif self.missing_subject == "global":
                mean = self.subject_stats.global_mean
                std = self.subject_stats.global_std
            else:
                raise KeyError(
                    f"No truthful references for subject '{sample.subject_id}'."
                )
            features = (features - mean) / std
        return {
            "features": features,
            "label": float(sample.label),
            "sample_id": sample.sample_id,
        }


def collate_features(items: list[dict[str, Any]]) -> dict[str, Any]:
    lengths = torch.tensor([item["features"].shape[0] for item in items], dtype=torch.long)
    max_length = int(lengths.max())
    feature_dim = items[0]["features"].shape[1]
    features = torch.zeros(len(items), max_length, feature_dim, dtype=torch.float32)
    mask = torch.zeros(len(items), max_length, dtype=torch.bool)
    for index, item in enumerate(items):
        length = item["features"].shape[0]
        features[index, :length] = item["features"]
        mask[index, :length] = True
    return {
        "features": features,
        "mask": mask,
        "labels": torch.tensor([item["label"] for item in items], dtype=torch.float32),
        "sample_ids": [item["sample_id"] for item in items],
    }

