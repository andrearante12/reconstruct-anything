"""Per-image patch encoder: a DINOv2-style ViT (with register tokens) that turns an image into patch tokens."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import Block


class PatchEncoder(nn.Module):
    def __init__(self, dim: int, depth: int, heads: int, patch: int, registers: int, pos_grid: int):
        super().__init__()
        self.patch = patch
        self.pos_grid = pos_grid
        self.registers = registers
        self.proj = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + pos_grid * pos_grid, dim))
        self.register_tokens = nn.Parameter(torch.zeros(1, registers, dim))
        self.blocks = nn.ModuleList([Block(dim, heads, norm_eps=1e-6) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def _pos_embed(self, grid_h: int, grid_w: int, dtype) -> torch.Tensor:
        """Learned position embedding, resampled from its square training grid to this image's grid."""
        g = self.pos_grid
        if (grid_h, grid_w) == (g, g):
            return self.pos_embed
        pos = self.pos_embed.float()
        grid = pos[:, 1:].reshape(1, g, g, -1).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, size=(grid_h, grid_w), mode="bicubic", antialias=True)
        grid = grid.permute(0, 2, 3, 1).reshape(1, grid_h * grid_w, -1)
        return torch.cat([pos[:, :1], grid], dim=1).to(dtype)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images: (N, 3, H, W), already mean/std normalised. Returns patch tokens (N, H/p * W/p, dim)."""
        N, _, H, W = images.shape
        x = self.proj(images).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(N, -1, -1), x], dim=1)
        x = x + self._pos_embed(H // self.patch, W // self.patch, x.dtype)
        # registers go between the class token and the patches, and get no position embedding
        x = torch.cat([x[:, :1], self.register_tokens.expand(N, -1, -1), x[:, 1:]], dim=1)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)[:, 1 + self.registers :]
