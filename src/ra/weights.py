"""Load the released VGGT-1B checkpoint into our model by renaming its parameters."""

import re
from pathlib import Path

import torch
from safetensors.torch import load_file

from . import paths
from .model.vggt import VGGT, VGGTConfig

_HEAD = r"^(depth|point)_head\."

# (pattern, replacement), applied in order to each checkpoint key
_RENAMES = [
    (r"^aggregator\.patch_embed\.patch_embed\.proj\.", "trunk.patch_encoder.proj."),
    (r"^aggregator\.patch_embed\.", "trunk.patch_encoder."),
    (r"^aggregator\.", "trunk."),
    (r"\.ls([12])\.gamma$", r".gamma\1"),
    (r"^camera_head\.trunk\.", "camera_head.blocks."),
    (r"^camera_head\.trunk_norm\.", "camera_head.out_norm."),
    (r"^camera_head\.empty_pose_tokens$", "camera_head.empty_pose"),
    (r"^camera_head\.poseLN_modulation\.1\.", "camera_head.modulation."),
    (r"^camera_head\.pose_branch\.", "camera_head.pose_mlp."),
    (_HEAD + r"projects\.", r"\1_head.project."),
    (_HEAD + r"resize_layers\.", r"\1_head.resize."),
    (_HEAD + r"scratch\.layer(\d)_rn\.", lambda m: f"{m[1]}_head.reduce.{int(m[2]) - 1}."),
    (_HEAD + r"scratch\.refinenet(\d)\.", lambda m: f"{m[1]}_head.fuse.{int(m[2]) - 1}."),
    (r"\.resConfUnit1\.", ".res_skip."),
    (r"\.resConfUnit2\.", ".res_out."),
    (_HEAD + r"scratch\.output_conv1\.", r"\1_head.head_conv1."),
    (_HEAD + r"scratch\.output_conv2\.0\.", r"\1_head.head_conv2."),
    (_HEAD + r"scratch\.output_conv2\.2\.", r"\1_head.head_conv3."),
]

# parts of the release we do not implement
_DROPPED = (r"^track_head\.", r"^aggregator\.patch_embed\.mask_token$")


def translate_key(key: str):
    """Checkpoint parameter name -> our parameter name, or None if we do not use it."""
    if any(re.search(p, key) for p in _DROPPED):
        return None
    for pattern, replacement in _RENAMES:
        key = re.sub(pattern, replacement, key)
    return key


def translate_state_dict(state: dict) -> dict:
    out = {}
    for key, value in state.items():
        new = translate_key(key)
        if new is not None:
            out[new] = value
    return out


def load_pretrained(checkpoint: Path = None, half_trunk: bool = False) -> VGGT:
    """Build the full-size model with the released weights (strict: every parameter must match).

    half_trunk stores the trunk in bfloat16, which halves its memory. Use it together with
    torch.autocast(dtype=torch.bfloat16); needed to fit an 8 GB GPU.
    """
    checkpoint = Path(checkpoint or paths.WEIGHTS / "VGGT-1B" / "model.safetensors")
    model = VGGT(VGGTConfig())
    model.load_state_dict(translate_state_dict(load_file(checkpoint)), strict=True)
    if half_trunk:
        model.trunk.to(torch.bfloat16)
    return model.eval()
