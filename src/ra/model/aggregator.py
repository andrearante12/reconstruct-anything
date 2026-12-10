"""The VGGT trunk: alternating frame-wise and global self-attention over the tokens of all frames."""

import torch
import torch.nn as nn

from .blocks import Block, rope_table
from .patch_embed import PatchEncoder

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Aggregator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dim = cfg.embed_dim
        self.cfg = cfg
        self.patch_encoder = PatchEncoder(dim, cfg.encoder_depth, cfg.heads, cfg.patch, cfg.registers, cfg.pos_grid)
        self.frame_blocks = nn.ModuleList([Block(dim, cfg.heads, qk_norm=True) for _ in range(cfg.depth)])
        self.global_blocks = nn.ModuleList([Block(dim, cfg.heads, qk_norm=True) for _ in range(cfg.depth)])
        # index 0 along dim 1 is used for the first (reference) frame, index 1 for every other frame
        self.camera_token = nn.Parameter(torch.randn(1, 2, 1, dim) * 1e-6)
        self.register_token = nn.Parameter(torch.randn(1, 2, cfg.registers, dim) * 1e-6)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    @property
    def patch_start(self) -> int:
        """Index of the first patch token within a frame (after the camera and register tokens)."""
        return 1 + self.cfg.registers

    def forward(self, images: torch.Tensor) -> dict:
        """images: (B, S, 3, H, W) in [0, 1].

        Returns {layer index: tokens (B, S, N, 2 * dim)} for the tapped layers, where the last dimension
        concatenates that layer's frame-attention output with its global-attention output.
        """
        cfg = self.cfg
        B, S, _, H, W = images.shape
        x = (images.flatten(0, 1) - self.mean) / self.std
        patches = self.patch_encoder(x)  # (B*S, P, C)

        which = torch.zeros(S, dtype=torch.long, device=images.device)
        which[1:] = 1
        special = torch.cat([self.camera_token[0, which], self.register_token[0, which]], dim=1)  # (S, 1+R, C)
        special = special.repeat(B, 1, 1).to(patches.dtype)
        tokens = torch.cat([special, patches], dim=1)
        N, C = tokens.shape[1:]

        head_dim = C // cfg.heads
        cos, sin = rope_table(H // cfg.patch, W // cfg.patch, self.patch_start, head_dim, cfg.rope_base, images.device)
        rope_frame = (cos, sin)  # every frame has the same grid, so this broadcasts over B*S
        rope_global = (cos.repeat(1, 1, S, 1), sin.repeat(1, 1, S, 1))

        taps = {}
        for i in range(cfg.depth):
            tokens = self.frame_blocks[i](tokens.view(B * S, N, C), rope_frame)
            frame_out = tokens
            tokens = self.global_blocks[i](tokens.view(B, S * N, C), rope_global)
            if i in cfg.tap_layers:
                taps[i] = torch.cat([frame_out.view(B, S, N, C), tokens.view(B, S, N, C)], dim=-1)
        return taps
