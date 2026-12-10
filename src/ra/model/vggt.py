"""The full model: trunk + camera head + depth head + point-map head (no tracking head)."""

from dataclasses import dataclass

import torch
import torch.nn as nn

from .aggregator import Aggregator
from .camera_head import CameraHead
from .dpt_head import DPTHead


@dataclass(frozen=True)
class VGGTConfig:
    embed_dim: int = 1024
    depth: int = 24  # trunk depth; each level is one frame block + one global block
    heads: int = 16
    patch: int = 14
    registers: int = 4
    encoder_depth: int = 24  # depth of the per-image patch encoder
    pos_grid: int = 37  # side of the patch encoder's learned position grid (518 / 14)
    rope_base: float = 100.0
    tap_layers: tuple = (4, 11, 17, 23)  # trunk layers fed to the dense heads; the last also feeds the camera head
    dpt_channels: tuple = (256, 512, 1024, 1024)
    dpt_features: int = 256
    camera_depth: int = 4
    camera_heads: int = 16


class VGGT(nn.Module):
    def __init__(self, cfg: VGGTConfig = VGGTConfig()):
        super().__init__()
        self.cfg = cfg
        dim = 2 * cfg.embed_dim
        self.trunk = Aggregator(cfg)
        self.camera_head = CameraHead(dim, cfg.camera_depth, cfg.camera_heads)
        self.depth_head = DPTHead(dim, 2, "exp", cfg)
        self.point_head = DPTHead(dim, 4, "inv_log", cfg)

    def predict_cameras(self, images: torch.Tensor) -> torch.Tensor:
        """Pose encodings (B, S, 9) only, skipping the dense heads. Same camera output as forward()."""
        if images.dim() == 4:
            images = images[None]
        taps = self.trunk(images)
        with torch.autocast(images.device.type, enabled=False):
            return self.camera_head(taps[self.cfg.tap_layers[-1]].float())[-1]

    def forward(self, images: torch.Tensor, dense: tuple = ("depth", "points")) -> dict:
        """images: (S, 3, H, W) or (B, S, 3, H, W) in [0, 1], H and W multiples of the patch size.

        The first image defines the world frame. Wrap the call in torch.autocast to run the trunk in
        half precision; the heads always run in float32. `dense` picks which dense heads to run;
        outputs of heads not run are None.
        """
        if images.dim() == 4:
            images = images[None]
        H, W = images.shape[-2:]
        taps = self.trunk(images)
        start = self.trunk.patch_start
        with torch.autocast(images.device.type, enabled=False):
            taps = {k: v.float() for k, v in taps.items()}
            poses = self.camera_head(taps[self.cfg.tap_layers[-1]])
            depth, depth_conf = self.depth_head(taps, (H, W), start) if "depth" in dense else (None, None)
            points, points_conf = self.point_head(taps, (H, W), start) if "points" in dense else (None, None)
        return {
            "pose_enc": poses[-1],  # (B, S, 9)
            "pose_enc_iters": poses,
            "depth": depth,  # (B, S, H, W, 1)
            "depth_conf": depth_conf,  # (B, S, H, W)
            "points": points,  # (B, S, H, W, 3), in the first camera's frame
            "points_conf": points_conf,  # (B, S, H, W)
            # last trunk layer, for small heads trained on cached features (src/ra/model/scale_head.py)
            "camera_tokens": taps[self.cfg.tap_layers[-1]][:, :, 0],  # (B, S, 2 * embed_dim)
            "patch_mean": taps[self.cfg.tap_layers[-1]][:, :, start:].mean(2),  # (B, S, 2 * embed_dim)
        }
