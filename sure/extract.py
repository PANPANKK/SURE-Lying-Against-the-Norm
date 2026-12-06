from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .encoder import InternVideo2Encoder, load_clip, load_encoder


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def dense_windows(
    num_frames: int,
    clip_length: int,
    window_stride: int,
) -> list[list[int]]:
    if num_frames <= 0:
        return []
    if num_frames < clip_length:
        denominator = max(clip_length - 1, 1)
        return [
            [
                min(round(index * (num_frames - 1) / denominator), num_frames - 1)
                for index in range(clip_length)
            ]
        ]
    starts = list(range(0, num_frames - clip_length + 1, window_stride))
    last_start = num_frames - clip_length
    if starts[-1] != last_start:
        starts.append(last_start)
    return [
        list(range(start, start + clip_length))
        for start in starts
    ]


def read_manifest(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                frame_dir = Path(row["frame_dir"])
                if not frame_dir.is_absolute():
                    frame_dir = path.parent / frame_dir
                rows.append(
                    {
                        "sample_id": str(row["sample_id"]),
                        "subject_id": str(row["subject_id"]),
                        "frame_dir": str(frame_dir),
                    }
                )
    return rows


def list_frames(frame_dir: Path) -> list[Path]:
    frames = sorted(
        path for path in frame_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not frames:
        raise ValueError(f"No decoded image frames found in {frame_dir}")
    return frames


def parse_dtype(name: str) -> torch.dtype:
    return {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }[name]


@torch.no_grad()
def encode_video(
    model: InternVideo2Encoder,
    frame_paths: list[Path],
    device: torch.device,
    dtype: torch.dtype,
    image_size: int,
    clip_length: int,
    window_stride: int,
    batch_size: int,
) -> dict[str, torch.Tensor]:
    windows = dense_windows(len(frame_paths), clip_length, window_stride)
    feature_batches: list[torch.Tensor] = []
    for offset in range(0, len(windows), batch_size):
        batch_windows = windows[offset : offset + batch_size]
        clips = [
            load_clip([frame_paths[index] for index in window], image_size)
            for window in batch_windows
        ]
        pixels = torch.from_numpy(np.stack(clips)).to(device=device, dtype=dtype)
        feature_batches.append(model(pixels, pool="cls").float().cpu())
    return {
        "features": torch.cat(feature_batches, dim=0).half(),
        "starts": torch.tensor([window[0] for window in windows], dtype=torch.long),
        "ends": torch.tensor([window[-1] + 1 for window in windows], dtype=torch.long),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract frozen dense video features.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--clip-length", type=int, default=8)
    parser.add_argument("--window-stride", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(
        args.device
        if torch.cuda.is_available() or args.device == "cpu"
        else "cpu"
    )
    dtype = parse_dtype(args.dtype)
    model = load_encoder(args.checkpoint, device, dtype)
    args.output_root.mkdir(parents=True, exist_ok=True)

    for row in tqdm(read_manifest(args.manifest), desc="extract"):
        output_dir = args.output_root / row["subject_id"]
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{row['sample_id']}.pt"
        if output_path.exists() and not args.overwrite:
            continue
        frames = list_frames(Path(row["frame_dir"]))
        item = encode_video(
            model=model,
            frame_paths=frames,
            device=device,
            dtype=dtype,
            image_size=args.image_size,
            clip_length=args.clip_length,
            window_stride=args.window_stride,
            batch_size=args.batch_size,
        )
        torch.save(item, output_path)


if __name__ == "__main__":
    main()

