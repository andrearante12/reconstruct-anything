"""Camera head: iteratively refines a 9-number pose encoding from each frame's camera token."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import Block, Mlp

POSE_DIM = 9  # translation (3), rotation quaternion xyzw (4), field of view height, width (2)


class CameraHead(nn.Module):
    def __init__(self, dim: int, depth: int = 4, heads: int = 16):
        super().__init__()
        self.token_norm = nn.LayerNorm(dim)
        self.empty_pose = nn.Parameter(torch.zeros(1, 1, POSE_DIM))
        self.embed_pose = nn.Linear(POSE_DIM, dim)
        self.modulation = nn.Linear(dim, 3 * dim)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(dim)
        self.pose_mlp = Mlp(dim, dim // 2, POSE_DIM)

    def forward(self, last_tokens: torch.Tensor, iterations: int = 4) -> list:
        """last_tokens: (B, S, N, dim) from the final trunk layer. Returns one (B, S, 9) per iteration.

        Note: the paper describes this head as four attention layers and a linear layer. The released
        model additionally runs it several times, each pass conditioned on the previous estimate.
        """
        tokens = self.token_norm(last_tokens[:, :, 0])  # camera token of every frame: (B, S, dim)
        B, S, _ = tokens.shape
        pose = None
        outputs = []
        for _ in range(iterations):
            previous = self.empty_pose.expand(B, S, -1) if pose is None else pose
            shift, scale, gate = self.modulation(F.silu(self.embed_pose(previous))).chunk(3, dim=-1)
            normed = F.layer_norm(tokens, tokens.shape[-1:], eps=1e-6)
            x = tokens + gate * (normed * (1 + scale) + shift)
            for block in self.blocks:  # attention here is across the S frames of a scene
                x = block(x)
            delta = self.pose_mlp(self.out_norm(x))
            pose = delta if pose is None else pose + delta
            # the field of view must be positive; translation and rotation are left as they are
            outputs.append(torch.cat([pose[..., :7], F.relu(pose[..., 7:])], dim=-1))
        return outputs
