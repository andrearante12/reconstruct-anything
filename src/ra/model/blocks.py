"""Transformer building blocks shared by the patch encoder, the trunk and the camera head."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def rope_table(grid_h: int, grid_w: int, n_special: int, head_dim: int, base: float, device) -> tuple:
    """Cos/sin tables for 2D rotary position embedding over one frame's tokens.

    Each attention head's features are split in two halves: the first is rotated by the token's row,
    the second by its column. Special tokens (camera, registers) sit at position 0 and are not rotated;
    patches start at position 1.

    Returns (cos, sin), each of shape (1, 1, n_special + grid_h * grid_w, head_dim).
    """
    half = head_dim // 2
    inv_freq = 1.0 / base ** (torch.arange(0, half, 2, device=device, dtype=torch.float32) / half)
    ys, xs = torch.meshgrid(torch.arange(grid_h, device=device), torch.arange(grid_w, device=device), indexing="ij")
    pos = torch.stack([ys, xs], dim=-1).reshape(-1, 2) + 1
    pos = torch.cat([pos.new_zeros(n_special, 2), pos], dim=0)
    angles = pos[:, :, None].float() * inv_freq  # (N, 2 axes, head_dim / 4)
    angles = torch.cat([angles, angles], dim=-1).flatten(1)  # (N, head_dim)
    return angles.cos()[None, None], angles.sin()[None, None]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate x of shape (B, heads, N, head_dim) by the tables from rope_table."""
    a, b = x.unflatten(-1, (2, 2, -1)).unbind(-2)  # per axis: first and second half of its features
    rotated = torch.stack([-b, a], dim=-2).flatten(-3)
    return x * cos + rotated * sin


class Mlp(nn.Module):
    def __init__(self, dim_in: int, dim_hidden: int, dim_out: int):
        super().__init__()
        self.fc1 = nn.Linear(dim_in, dim_hidden)
        self.fc2 = nn.Linear(dim_hidden, dim_out)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, qk_norm: bool):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.q_norm = nn.LayerNorm(dim // heads) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(dim // heads) if qk_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, rope=None):
        B, N, C = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class Block(nn.Module):
    """Pre-norm transformer block with LayerScale on both residual branches."""

    def __init__(self, dim: int, heads: int, qk_norm: bool = False, norm_eps: float = 1e-5, mlp_ratio: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=norm_eps)
        self.attn = Attention(dim, heads, qk_norm)
        self.gamma1 = nn.Parameter(torch.ones(dim))
        self.norm2 = nn.LayerNorm(dim, eps=norm_eps)
        self.mlp = Mlp(dim, dim * mlp_ratio, dim)
        self.gamma2 = nn.Parameter(torch.ones(dim))

    def forward(self, x, rope=None):
        x = x + self.gamma1 * self.attn(self.norm1(x), rope)
        x = x + self.gamma2 * self.mlp(self.norm2(x))
        return x
