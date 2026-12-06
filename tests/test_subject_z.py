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


def test_reference_swap_full_coverage_without_self_leakage(tmp_path) -> None:
    # Train subject establishes the global std floor (train-only)
    torch.save(torch.tensor([[0.0, 0.0], [2.0, 2.0]]), tmp_path / "tr_t1.pt")
    torch.save(torch.tensor([[0.0, 0.0], [2.0, 2.0]]), tmp_path / "tr_t2.pt")
    # Unseen test subject has 2 primary truthful clips (mean 0) + 2 alternate truthful clips (mean 10)
    torch.save(torch.tensor([[-1.0, -1.0], [1.0, 1.0]]), tmp_path / "te_t1.pt")
    torch.save(torch.tensor([[-1.0, -1.0], [1.0, 1.0]]), tmp_path / "te_t2.pt")
    torch.save(torch.tensor([[9.0, 9.0], [11.0, 11.0]]), tmp_path / "te_t3.pt")
    torch.save(torch.tensor([[9.0, 9.0], [11.0, 11.0]]), tmp_path / "te_t4.pt")
    torch.save(torch.tensor([[5.0, 5.0]]), tmp_path / "te_lie.pt")

    rows = [
        {"sample_id": "tr_t1", "subject_id": "train_s", "label": 0, "split": "train", "feature_path": "tr_t1.pt"},
        {"sample_id": "tr_t2", "subject_id": "train_s", "label": 0, "split": "train", "feature_path": "tr_t2.pt"},
        {"sample_id": "te_t1", "subject_id": "test_s", "label": 0, "split": "test", "feature_path": "te_t1.pt"},
        {"sample_id": "te_t2", "subject_id": "test_s", "label": 0, "split": "test", "feature_path": "te_t2.pt"},
        {"sample_id": "te_t3", "subject_id": "test_s", "label": 0, "split": "test", "feature_path": "te_t3.pt"},
        {"sample_id": "te_t4", "subject_id": "test_s", "label": 0, "split": "test", "feature_path": "te_t4.pt"},
        {"sample_id": "te_lie", "subject_id": "test_s", "label": 1, "split": "test", "feature_path": "te_lie.pt"},
    ]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    samples = load_manifest(manifest)

    # K=1 with reference_swap: primary={te_t1} (mean 0, std 1), swap={te_t2} (mean 0, std 1)
    # Wait: test K=2 where primary={te_t1, te_t2} (mean 0, std 1) and swap={te_t3, te_t4} (mean 10, std 1)
    # Add 2 more train clips for train_s so K=2 has 2K=4 truthful clips for train_s too
    torch.save(torch.tensor([[0.0, 0.0], [2.0, 2.0]]), tmp_path / "tr_t3.pt")
    torch.save(torch.tensor([[0.0, 0.0], [2.0, 2.0]]), tmp_path / "tr_t4.pt")
    rows.extend([
        {"sample_id": "tr_t3", "subject_id": "train_s", "label": 0, "split": "train", "feature_path": "tr_t3.pt"},
        {"sample_id": "tr_t4", "subject_id": "train_s", "label": 0, "split": "train", "feature_path": "tr_t4.pt"},
    ])
    manifest.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    samples = load_manifest(manifest)

    stats = compute_subject_stats(
        samples, input_dim=2, max_references=2, sigma_min=1e-3, sigma_floor_fraction=0.05, reference_swap=True
    )
    # Global stats must come strictly from train_s (mean=1.0, std=1.0), unaffected by test_s
    assert torch.allclose(stats.global_mean, torch.tensor([1.0, 1.0]))
    assert torch.allclose(stats.global_std, torch.tensor([1.0, 1.0]))

    # All 5 test clips (100% coverage) are evaluated without dropping primary references
    test_ds = FeatureDataset(select_split(samples, "test"), input_dim=2, subject_stats=stats, norm_mode="subject_z")
    assert len(test_ds) == 5
    by_id = {item["sample_id"]: item["features"] for item in test_ds}
    # Primary ref te_t1 ([-1, 1]) is normalized against swapped bank (mean 10, std 1) -> [-11, -9]
    assert torch.allclose(by_id["te_t1"], torch.tensor([[-11.0, -11.0], [-9.0, -9.0]]))
    # Alternate ref te_t3 ([9, 11]) is normalized against primary bank (mean 0, std 1) -> [9, 11]
    assert torch.allclose(by_id["te_t3"], torch.tensor([[9.0, 9.0], [11.0, 11.0]]))
    # Deceptive clip te_lie ([5]) is normalized against primary bank (mean 0, std 1) -> [5]
    assert torch.allclose(by_id["te_lie"], torch.tensor([[5.0, 5.0]]))


def test_within_video_z_requires_no_subject_stats(tmp_path) -> None:
    torch.save(torch.tensor([[1.0, 5.0], [3.0, 9.0]]), tmp_path / "clip.pt")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"sample_id": "clip", "subject_id": "s1", "label": 1, "split": "test", "feature_path": "clip.pt"}) + "\n",
        encoding="utf-8",
    )
    samples = load_manifest(manifest)
    dataset = FeatureDataset(select_split(samples, "test"), input_dim=2, subject_stats=None, norm_mode="within_video_z")
    assert torch.allclose(dataset[0]["features"], torch.tensor([[-1.0, -1.0], [1.0, 1.0]]))
