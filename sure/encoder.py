from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as functional


class LayerScale(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dimension))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values * self.gamma


class FeedForward(nn.Module):
    def __init__(self, dimension: int, hidden_dimension: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dimension, hidden_dimension)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dimension, dimension)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(values)))


class BiasFreeLayerNorm(nn.Module):
    def __init__(self, dimension: int, epsilon: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dimension))
        self.epsilon = epsilon

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return functional.layer_norm(
            values,
            (values.shape[-1],),
            self.weight,
            None,
            self.epsilon,
        )


class Attention(nn.Module):
    def __init__(self, dimension: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dimension = dimension // num_heads
        self.scale = self.head_dimension**-0.5
        self.qkv = nn.Linear(dimension, dimension * 3, bias=False)
        self.q_norm = BiasFreeLayerNorm(dimension)
        self.k_norm = BiasFreeLayerNorm(dimension)
        self.proj = nn.Linear(dimension, dimension)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        batch_size, num_tokens, dimension = values.shape
        qkv = (
            self.qkv(values)
            .reshape(batch_size, num_tokens, 3, dimension)
            .permute(2, 0, 1, 3)
        )
        query = (
            self.q_norm(qkv[0])
            .reshape(batch_size, num_tokens, self.num_heads, self.head_dimension)
            .transpose(1, 2)
        )
        key = (
            self.k_norm(qkv[1])
            .reshape(batch_size, num_tokens, self.num_heads, self.head_dimension)
            .transpose(1, 2)
        )
        value = (
            qkv[2]
            .reshape(batch_size, num_tokens, self.num_heads, self.head_dimension)
            .transpose(1, 2)
        )
        attended = functional.scaled_dot_product_attention(
            query,
            key,
            value,
            scale=self.scale,
        )
        attended = attended.transpose(1, 2).reshape(
            batch_size, num_tokens, dimension
        )
        return self.proj(attended)


class EncoderBlock(nn.Module):
    def __init__(
        self,
        dimension: int,
        num_heads: int,
        mlp_hidden_dimension: int,
    ) -> None:
        super().__init__()
        self.norm1 = BiasFreeLayerNorm(dimension)
        self.attn = Attention(dimension, num_heads)
        self.ls1 = LayerScale(dimension)
        self.norm2 = BiasFreeLayerNorm(dimension)
        self.mlp = FeedForward(dimension, mlp_hidden_dimension)
        self.ls2 = LayerScale(dimension)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = values + self.ls1(self.attn(self.norm1(values)))
        values = values + self.ls2(self.mlp(self.norm2(values)))
        return values


class InternVideo2Encoder(nn.Module):
    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 14,
        num_frames: int = 8,
        dimension: int = 1408,
        depth: int = 40,
        num_heads: int = 16,
        mlp_hidden_dimension: int = 6144,
    ) -> None:
        super().__init__()
        self.num_frames = num_frames
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv3d(
            3,
            dimension,
            kernel_size=(1, patch_size, patch_size),
            stride=(1, patch_size, patch_size),
        )
        num_patches = (
            num_frames * (image_size // patch_size) * (image_size // patch_size)
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dimension))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dimension))
        self.blocks = nn.ModuleList(
            [
                EncoderBlock(
                    dimension=dimension,
                    num_heads=num_heads,
                    mlp_hidden_dimension=mlp_hidden_dimension,
                )
                for _ in range(depth)
            ]
        )

    def forward_features(self, pixels: torch.Tensor) -> torch.Tensor:
        values = self.patch_embed.proj(pixels).flatten(2).transpose(1, 2)
        class_token = self.cls_token.expand(values.shape[0], -1, -1)
        values = torch.cat([class_token, values], dim=1) + self.pos_embed
        for block in self.blocks:
            values = block(values)
        return values

    def forward(self, pixels: torch.Tensor, pool: str = "cls") -> torch.Tensor:
        values = self.forward_features(pixels)
        if pool == "mean":
            return values[:, 1:].mean(dim=1)
        return values[:, 0]


def load_encoder(
    checkpoint_path: str | Path,
    device: torch.device,
    dtype: torch.dtype,
) -> InternVideo2Encoder:
    model = InternVideo2Encoder()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint["module"] if isinstance(checkpoint, dict) and "module" in checkpoint else checkpoint
    model_state = model.state_dict()
    compatible = {
        key: value
        for key, value in state.items()
        if key in model_state and tuple(value.shape) == tuple(model_state[key].shape)
    }
    missing, _ = model.load_state_dict(compatible, strict=False)
    critical_prefixes = ("patch_embed", "cls_token", "pos_embed", "blocks.")
    critical_missing = [
        key for key in missing if key.startswith(critical_prefixes)
    ]
    if critical_missing:
        preview = ", ".join(critical_missing[:5])
        raise RuntimeError(f"Checkpoint is missing critical encoder weights: {preview}")
    return model.to(device=device, dtype=dtype).eval()


def load_frame(path: str | Path, image_size: int = 224) -> np.ndarray:
    with Image.open(path) as image:
        image = image.convert("RGB")
        image = image.resize(
            (image_size, image_size),
            Image.Resampling.BICUBIC,
        )
        values = np.asarray(image).astype(np.float32) / 255.0
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    return ((values - mean) / std).transpose(2, 0, 1)


def load_clip(paths: list[Path], image_size: int = 224) -> np.ndarray:
    return np.stack([load_frame(path, image_size) for path in paths], axis=1)
