import json

import torch

from sure.data import (
    FeatureDataset,
    compute_global_stats,
    compute_subject_stats,
    load_manifest,
    select_split,
)


def test_subject_z_uses_truthful_references(tmp_path) -> None:
    torch.save(torch.tensor([[1.0, 3.0], [3.0, 5.0]]), tmp_path / "reference.pt")
    torch.save(torch.tensor([[3.0, 5.0]]), tmp_path / "target.pt")
    rows = [
        {
            "sample_id": "reference",
            "subject_id": "subject",
            "label": 0,
            "split": "reference",
            "feature_path": "reference.pt",
        },
        {
            "sample_id": "target",
            "subject_id": "subject",
            "label": 1,
            "split": "train",
            "feature_path": "target.pt",
        },
    ]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    samples = load_manifest(manifest)
    stats = compute_subject_stats(samples, 2, 3, 1e-3, 0.05)
    dataset = FeatureDataset(select_split(samples, "train"), 2, True, stats)
    transformed = dataset[0]["features"]
    assert torch.allclose(transformed, torch.tensor([[1.0, 1.0]]))



def test_global_z_uses_truthful_training_samples(tmp_path) -> None:
    torch.save(torch.tensor([[0.0, 2.0], [2.0, 4.0]]), tmp_path / "truth.pt")
    torch.save(torch.tensor([[3.0, 5.0]]), tmp_path / "lie.pt")
    rows = [
        {
            "sample_id": "truth",
            "subject_id": "s1",
            "label": 0,
            "split": "train",
            "feature_path": "truth.pt",
        },
        {
            "sample_id": "lie",
            "subject_id": "s2",
            "label": 1,
            "split": "test",
            "feature_path": "lie.pt",
        },
    ]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    samples = load_manifest(manifest)
    stats = compute_global_stats(samples, 2, 1e-3)
    dataset = FeatureDataset(
        select_split(samples, "test"),
        input_dim=2,
        subject_z_enabled=True,
        subject_stats=stats,
        missing_subject="global",
    )
    transformed = dataset[0]["features"]
    assert torch.allclose(transformed, torch.tensor([[2.0, 2.0]]))
