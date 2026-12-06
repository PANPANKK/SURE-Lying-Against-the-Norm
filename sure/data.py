from __future__ import annotations

import json
from dataclasses import dataclass, field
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
    swap_means: dict[str, torch.Tensor] = field(default_factory=dict)
    swap_stds: dict[str, torch.Tensor] = field(default_factory=dict)
    primary_ref_ids: dict[str, set[str]] = field(default_factory=dict)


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


def _load_validated(sample: Sample, input_dim: int) -> torch.Tensor:
    features = load_features(sample.feature_path)
    if features.shape[1] != input_dim:
        raise ValueError(
            f"{sample.sample_id} has dimension {features.shape[1]}, expected {input_dim}."
        )
    return features


def _compute_train_global_stats(
    samples: list[Sample],
    input_dim: int,
    sigma_min: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate population mean/std strictly from truthful training/enrollment clips."""
    train_subjects = {s.subject_id for s in samples if s.split == "train"}
    truthful = [
        s
        for s in samples
        if s.label == 0
        and (s.split == "train" or (s.split == "reference" and s.subject_id in train_subjects))
    ]
    if not truthful:
        truthful = [s for s in samples if s.split == "reference" and s.label == 0]
    if not truthful:
        raise ValueError("At least one truthful training or reference sample is required.")
    global_features = torch.cat([_load_validated(s, input_dim) for s in truthful], dim=0)
    global_mean = global_features.mean(dim=0)
    global_std = global_features.std(dim=0, unbiased=False).clamp_min(sigma_min)
    return global_mean, global_std


def compute_subject_stats(
    samples: list[Sample],
    input_dim: int,
    max_references: int,
    sigma_min: float,
    sigma_floor_fraction: float,
    reference_swap: bool = False,
) -> SubjectStats:
    """Compute subject-specific truthful baselines for Subject-Z.

    When ``reference_swap`` is False (e.g., MDPE), baselines are estimated strictly from
    dedicated ``split == "reference"`` rows (up to ``max_references`` per subject).

    When ``reference_swap`` is True (full-coverage protocol for SEUMLD), all clips of
    every subject remain in the evaluated target pool (preserving exact dataset size and
    class balance). For each subject, the first ``K = max_references`` truthful clips form
    the primary reference bank and the next ``K`` disjoint truthful clips form the swapped
    reference bank used when evaluating the primary reference clips themselves, ensuring
    100% sample coverage with zero self-reference leakage.
    """
    global_mean, global_std = _compute_train_global_stats(samples, input_dim, sigma_min)
    std_floor = (global_std * sigma_floor_fraction).clamp_min(sigma_min)

    if not reference_swap:
        references_by_subject: dict[str, list[Sample]] = {}
        for sample in samples:
            if sample.split == "reference":
                references_by_subject.setdefault(sample.subject_id, []).append(sample)
        if not references_by_subject:
            raise ValueError("Subject-Z is enabled but no truthful references were provided.")

        means: dict[str, torch.Tensor] = {}
        stds: dict[str, torch.Tensor] = {}
        primary_ref_ids: dict[str, set[str]] = {}
        for subject_id, references in references_by_subject.items():
            selected = sorted(references, key=lambda item: item.sample_id)[:max_references]
            features = torch.cat([_load_validated(item, input_dim) for item in selected], dim=0)
            means[subject_id] = features.mean(dim=0)
            stds[subject_id] = torch.maximum(features.std(dim=0, unbiased=False), std_floor)
            primary_ref_ids[subject_id] = {item.sample_id for item in selected}
        return SubjectStats(means, stds, global_mean, global_std, primary_ref_ids=primary_ref_ids)

    # Full-coverage reference/target swap protocol (disjoint primary & alternate banks).
    # For any subject present in reference/train, references come strictly from reference/train
    # (never from validation/test). For unseen subject-disjoint validation/test subjects
    # (e.g., SEUMLD folds), primary and swapped banks come from disjoint truthful clips of that
    # subject so 100% of clips are evaluated with zero self-reference leakage.
    train_or_ref_truthful: dict[str, list[Sample]] = {}
    all_truthful: dict[str, list[Sample]] = {}
    for sample in samples:
        if sample.label == 0:
            all_truthful.setdefault(sample.subject_id, []).append(sample)
            if sample.split in {"reference", "train"}:
                train_or_ref_truthful.setdefault(sample.subject_id, []).append(sample)
    if not all_truthful:
        raise ValueError("Subject-Z with reference_swap requires truthful samples.")

    means = {}
    stds = {}
    swap_means: dict[str, torch.Tensor] = {}
    swap_stds: dict[str, torch.Tensor] = {}
    primary_ref_ids = {}
    for subject_id, truthful_clips in all_truthful.items():
        pool = train_or_ref_truthful.get(subject_id, truthful_clips)
        # Prefer explicit reference rows first (if any), then deterministic sample_id order
        ordered = sorted(
            pool,
            key=lambda item: (0 if item.split == "reference" else 1, item.sample_id),
        )
        if len(ordered) < 2 * max_references:
            raise ValueError(
                f"Subject '{subject_id}' has only {len(ordered)} truthful clips; "
                f"reference_swap with K={max_references} requires at least {2 * max_references} "
                f"disjoint truthful clips per subject."
            )
        primary = ordered[:max_references]
        alternate = ordered[max_references : 2 * max_references]

        prim_feats = torch.cat([_load_validated(item, input_dim) for item in primary], dim=0)
        alt_feats = torch.cat([_load_validated(item, input_dim) for item in alternate], dim=0)

        means[subject_id] = prim_feats.mean(dim=0)
        stds[subject_id] = torch.maximum(prim_feats.std(dim=0, unbiased=False), std_floor)
        swap_means[subject_id] = alt_feats.mean(dim=0)
        swap_stds[subject_id] = torch.maximum(alt_feats.std(dim=0, unbiased=False), std_floor)
        primary_ref_ids[subject_id] = {item.sample_id for item in primary}

    return SubjectStats(
        means=means,
        stds=stds,
        global_mean=global_mean,
        global_std=global_std,
        swap_means=swap_means,
        swap_stds=swap_stds,
        primary_ref_ids=primary_ref_ids,
    )


def compute_global_stats(
    samples: list[Sample],
    input_dim: int,
    sigma_min: float,
) -> SubjectStats:
    """Compute population Global-Z statistics strictly from truthful training clips."""
    global_mean, global_std = _compute_train_global_stats(samples, input_dim, sigma_min)
    return SubjectStats({}, {}, global_mean, global_std)


class FeatureDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        samples: list[Sample],
        input_dim: int,
        subject_z_enabled: bool = True,
        subject_stats: SubjectStats | None = None,
        missing_subject: str = "error",
        norm_mode: str | None = None,
        sigma_min: float = 1e-3,
    ) -> None:
        self.samples = samples
        self.input_dim = input_dim
        self.subject_stats = subject_stats
        self.missing_subject = missing_subject
        self.sigma_min = sigma_min
        if norm_mode is not None:
            self.norm_mode = norm_mode.lower()
        else:
            self.norm_mode = "subject_z" if subject_z_enabled else "none"

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        features = _load_validated(sample, self.input_dim)

        if self.norm_mode == "within_video_z":
            video_mean = features.mean(dim=0, keepdim=True)
            video_std = features.std(dim=0, unbiased=False, keepdim=True).clamp_min(self.sigma_min)
            features = (features - video_mean) / video_std
        elif self.norm_mode == "global_z":
            if self.subject_stats is None:
                raise RuntimeError("Global-Z statistics have not been initialized.")
            features = (features - self.subject_stats.global_mean) / self.subject_stats.global_std
        elif self.norm_mode == "subject_z":
            if self.subject_stats is None:
                raise RuntimeError("Subject statistics have not been initialized.")
            if sample.subject_id in self.subject_stats.means:
                in_primary = sample.sample_id in self.subject_stats.primary_ref_ids.get(
                    sample.subject_id, set()
                )
                if in_primary and sample.subject_id in self.subject_stats.swap_means:
                    mean = self.subject_stats.swap_means[sample.subject_id]
                    std = self.subject_stats.swap_stds[sample.subject_id]
                elif in_primary:
                    raise RuntimeError(
                        f"Target sample '{sample.sample_id}' overlaps with its own reference set "
                        f"for subject '{sample.subject_id}'. Enable reference_swap for full-coverage evaluation."
                    )
                else:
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
        elif self.norm_mode != "none":
            raise ValueError(f"Unsupported normalization mode: {self.norm_mode}")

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
