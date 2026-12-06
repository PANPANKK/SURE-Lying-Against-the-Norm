from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create synthetic pipeline-check data.")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    feature_dir = output / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(7)
    rows: list[dict[str, object]] = []
    splits = [("train", 8), ("validation", 4), ("test", 4)]
    for subject_index in range(2):
        subject_id = f"subject_{subject_index:02d}"
        for reference_index in range(3):
            sample_id = f"{subject_id}_reference_{reference_index}"
            features = torch.randn(6, 16, generator=generator) * 0.5
            torch.save(features, feature_dir / f"{sample_id}.pt")
            rows.append(
                {
                    "sample_id": sample_id,
                    "subject_id": subject_id,
                    "label": 0,
                    "split": "reference",
                    "feature_path": f"features/{sample_id}.pt",
                }
            )
        for split, count in splits:
            for item_index in range(count):
                label = item_index % 2
                sample_id = f"{subject_id}_{split}_{item_index}"
                features = torch.randn(5 + item_index % 3, 16, generator=generator)
                features = features + float(label) * 0.35
                torch.save(features, feature_dir / f"{sample_id}.pt")
                rows.append(
                    {
                        "sample_id": sample_id,
                        "subject_id": subject_id,
                        "label": label,
                        "split": split,
                        "feature_path": f"features/{sample_id}.pt",
                    }
                )
    with (output / "manifest.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(output / "manifest.jsonl")


if __name__ == "__main__":
    main()

