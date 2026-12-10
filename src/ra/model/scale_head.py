"""Metric scale head: one number per group of frames, the log of metres per unit of the model's depth.

The model's depth and points are in a per-scene normalised unit. This head reads the frozen trunk's
per-frame tokens (camera token, optionally the mean patch token) and predicts the factor to metres.
It is our addition; the released model has nothing like it.
"""

import torch
import torch.nn as nn

from .blocks import Block


class ScaleHead(nn.Module):
    def __init__(self, dim_in: int, width: int = 256, depth: int = 2, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim_in)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(dim_in, width)
        self.blocks = nn.ModuleList([Block(width, heads) for _ in range(depth)])  # attention across frames
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))
        self.offset = nn.Parameter(torch.zeros(()))  # set to the training median before training

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (B, S, dim_in). Returns (B,) log scale."""
        x = self.proj(self.drop(self.norm(tokens)))
        for block in self.blocks:
            x = block(x)
        return self.out(x.mean(1)).squeeze(-1) + self.offset
