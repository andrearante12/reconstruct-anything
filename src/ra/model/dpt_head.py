"""Dense prediction head (DPT-style): turns trunk tokens from four depths into a per-pixel map + confidence."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def uv_embedding(grid_h: int, grid_w: int, channels: int, aspect: float, device, base: float = 100.0) -> torch.Tensor:
    """Sine/cosine embedding of normalised pixel-grid coordinates, shape (channels, grid_h, grid_w).

    Coordinates span a rectangle with the image's aspect ratio and unit diagonal, sampled at cell centres.
    Half the channels encode x and half encode y.
    """
    diag = (aspect**2 + 1.0) ** 0.5
    span_x, span_y = aspect / diag, 1.0 / diag
    xs = torch.linspace(-span_x * (grid_w - 1) / grid_w, span_x * (grid_w - 1) / grid_w, grid_w, device=device)
    ys = torch.linspace(-span_y * (grid_h - 1) / grid_h, span_y * (grid_h - 1) / grid_h, grid_h, device=device)
    quarter = channels // 4
    omega = 1.0 / base ** (torch.arange(quarter, device=device, dtype=torch.float64) / quarter)

    def encode(coords):  # (n,) -> (n, channels / 2)
        angles = coords.double()[:, None] * omega
        return torch.cat([angles.sin(), angles.cos()], dim=1).float()

    ex = encode(xs)[None, :, :].expand(grid_h, grid_w, -1)
    ey = encode(ys)[:, None, :].expand(grid_h, grid_w, -1)
    return torch.cat([ex, ey], dim=-1).permute(2, 0, 1)


class ResidualConv(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        # The skip connection carries relu(x), not x. The reference uses an in-place ReLU on its input,
        # which has this effect, and the released weights were trained that way.
        x = F.relu(x)
        return self.conv2(F.relu(self.conv1(x))) + x


class Fusion(nn.Module):
    """Merge a coarser feature map with a skip connection, upsample, and project."""

    def __init__(self, ch: int, has_skip: bool):
        super().__init__()
        self.res_skip = ResidualConv(ch) if has_skip else None
        self.res_out = ResidualConv(ch)
        self.out_conv = nn.Conv2d(ch, ch, 1)

    def forward(self, x, skip=None, size=None):
        if self.res_skip is not None:
            x = x + self.res_skip(skip)
        x = self.res_out(x)
        if size is None:
            size = (x.shape[-2] * 2, x.shape[-1] * 2)
        x = F.interpolate(x, size=tuple(size), mode="bilinear", align_corners=True)
        return self.out_conv(x)


class DPTHead(nn.Module):
    """out_dim counts the confidence channel: 2 for depth (1 + 1), 4 for point maps (3 + 1)."""

    def __init__(self, dim: int, out_dim: int, activation: str, cfg, frames_per_chunk: int = 8):
        super().__init__()
        ch, feat = cfg.dpt_channels, cfg.dpt_features
        self.patch = cfg.patch
        self.tap_layers = cfg.tap_layers
        self.activation = activation
        self.frames_per_chunk = frames_per_chunk
        self.norm = nn.LayerNorm(dim)
        self.project = nn.ModuleList([nn.Conv2d(dim, c, 1) for c in ch])
        # bring the four taps to 4x, 2x, 1x and 0.5x the patch-grid resolution
        self.resize = nn.ModuleList(
            [
                nn.ConvTranspose2d(ch[0], ch[0], 4, stride=4),
                nn.ConvTranspose2d(ch[1], ch[1], 2, stride=2),
                nn.Identity(),
                nn.Conv2d(ch[3], ch[3], 3, stride=2, padding=1),
            ]
        )
        self.reduce = nn.ModuleList([nn.Conv2d(c, feat, 3, padding=1, bias=False) for c in ch])
        self.fuse = nn.ModuleList([Fusion(feat, has_skip=i < 3) for i in range(4)])
        self.head_conv1 = nn.Conv2d(feat, feat // 2, 3, padding=1)
        self.head_conv2 = nn.Conv2d(feat // 2, 32, 3, padding=1)
        self.head_conv3 = nn.Conv2d(32, out_dim, 1)

    def forward(self, taps: dict, image_hw: tuple, patch_start: int) -> tuple:
        """taps: {layer: (B, S, N, dim)}. Returns (values (B, S, H, W, out_dim - 1), confidence (B, S, H, W))."""
        S = next(iter(taps.values())).shape[1]
        values, confs = [], []
        for start in range(0, S, self.frames_per_chunk):  # frames are independent here; chunking saves memory
            chunk = {k: v[:, start : start + self.frames_per_chunk] for k, v in taps.items()}
            v, c = self._forward_chunk(chunk, image_hw, patch_start)
            values.append(v)
            confs.append(c)
        return torch.cat(values, dim=1), torch.cat(confs, dim=1)

    def _forward_chunk(self, taps, image_hw, patch_start):
        H, W = image_hw
        gh, gw = H // self.patch, W // self.patch
        aspect = W / H
        B, S = next(iter(taps.values())).shape[:2]

        def add_pos(x):
            return x + 0.1 * uv_embedding(x.shape[-2], x.shape[-1], x.shape[1], aspect, x.device).to(x.dtype)

        levels = []
        for i, layer in enumerate(self.tap_layers):
            x = self.norm(taps[layer][:, :, patch_start:].flatten(0, 1))  # (B*S, P, dim)
            x = x.transpose(1, 2).reshape(B * S, -1, gh, gw)
            x = self.resize[i](add_pos(self.project[i](x)))
            levels.append(self.reduce[i](x))

        x = self.fuse[3](levels[3], size=levels[2].shape[-2:])
        x = self.fuse[2](x, levels[2], size=levels[1].shape[-2:])
        x = self.fuse[1](x, levels[1], size=levels[0].shape[-2:])
        x = self.fuse[0](x, levels[0])
        x = self.head_conv1(x)
        x = add_pos(F.interpolate(x, size=(gh * self.patch, gw * self.patch), mode="bilinear", align_corners=True))
        x = self.head_conv3(F.relu(self.head_conv2(x))).permute(0, 2, 3, 1)  # (B*S, H, W, out_dim)

        raw, raw_conf = x[..., :-1], x[..., -1]
        if self.activation == "exp":  # depth: strictly positive
            values = raw.exp()
        elif self.activation == "inv_log":  # points: signed, with large dynamic range
            values = raw.sign() * torch.expm1(raw.abs())
        else:
            raise ValueError(self.activation)
        conf = 1 + raw_conf.exp()
        return values.unflatten(0, (B, S)), conf.unflatten(0, (B, S))
