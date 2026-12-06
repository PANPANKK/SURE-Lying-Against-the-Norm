from __future__ import annotations

import math

import torch
from torch import nn


class SparseEvidenceExpert(nn.Module):
    def __init__(
        self,
        input_dim: int,
        projection_dim: int,
        dropout: float,
        sparse_ratio: float,
    ) -> None:
        super().__init__()
        self.sparse_ratio = sparse_ratio
        self.projection = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, projection_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(projection_dim, projection_dim),
            nn.LayerNorm(projection_dim),
        )
        evidence_dim = projection_dim * 3 + 1
        self.scorer = nn.Sequential(
            nn.Linear(evidence_dim, projection_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(projection_dim, 1),
        )
        self.video_bias = nn.Parameter(torch.zeros(()))

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        states = self.projection(features)
        previous = torch.cat([states[:, :1], states[:, :-1]], dim=1)
        delta = states - previous
        cosine_change = 1.0 - nn.functional.cosine_similarity(
            states, previous, dim=-1, eps=1e-6
        )
        descriptors = torch.cat(
            [states, delta, delta.abs(), cosine_change.unsqueeze(-1)], dim=-1
        )
        local_logits = self.scorer(descriptors).squeeze(-1)
        local_logits = local_logits.masked_fill(~mask, float("-inf"))

        video_logits: list[torch.Tensor] = []
        selected_masks = torch.zeros_like(mask)
        for batch_index in range(features.shape[0]):
            valid_count = int(mask[batch_index].sum())
            selected_count = min(
                valid_count, max(1, math.ceil(valid_count * self.sparse_ratio))
            )
            selected = torch.topk(
                local_logits[batch_index, :valid_count],
                k=selected_count,
                largest=True,
                sorted=False,
            ).indices
            selected_masks[batch_index, selected] = True
            video_logits.append(local_logits[batch_index, selected].mean())
        return {
            "video_logits": torch.stack(video_logits) + self.video_bias,
            "local_logits": local_logits,
            "selected_mask": selected_masks,
        }

