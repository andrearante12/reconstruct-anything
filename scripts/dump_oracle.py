"""Run the OFFICIAL VGGT model in float32 on CPU and save inputs, intermediate activations and outputs.

These files are the ground truth for tests/test_parity.py. CPU + float32 keeps the reference free of
half-precision rounding, so our reimplementation can be compared tightly.

    python scripts/dump_oracle.py
"""

import argparse
import sys
from pathlib import Path

import torch

from ra import paths

# name -> (example folder, number of frames, official preprocessing mode)
SCENES = {
    "kitchen4": ("kitchen", 4, "crop"),  # 350 x 518: position embedding must be resampled
    "room3": ("room", 3, "crop"),
    "kitchen2_square": ("kitchen", 2, "pad"),  # 518 x 518: position embedding used as stored
    "single": ("kitchen", 1, "crop"),  # one frame: no "other frame" tokens at all
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", type=Path, default=Path.home() / "ra_ref" / "vggt")
    p.add_argument("--weights", type=Path, default=paths.WEIGHTS / "VGGT-1B")
    p.add_argument("--out", type=Path, default=paths.ORACLE)
    args = p.parse_args()

    sys.path.insert(0, str(args.ref))
    from vggt.models.vggt import VGGT
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    model = VGGT.from_pretrained(str(args.weights)).eval()
    model.track_head = None

    captured = {}
    model.aggregator.patch_embed.register_forward_hook(
        lambda mod, inp, out: captured.__setitem__("patch_tokens", out["x_norm_patchtokens"])
    )
    model.aggregator.register_forward_hook(lambda mod, inp, out: captured.__setitem__("taps", out[0]))

    args.out.mkdir(parents=True, exist_ok=True)
    for name, (folder, frames, mode) in SCENES.items():
        image_dir = args.ref / "examples" / folder / "images"
        files = sorted(str(f) for f in image_dir.iterdir())[:frames]
        images = load_and_preprocess_images(files, mode=mode)
        with torch.no_grad():
            out = model(images)
        extri, intri = pose_encoding_to_extri_intri(out["pose_enc"], images.shape[-2:])
        unprojected = unproject_depth_map_to_point_map(out["depth"][0], extri[0], intri[0])
        record = {
            "files": files,
            "mode": mode,
            "images": images,
            "patch_tokens": captured["patch_tokens"],
            "taps": {i: t for i, t in enumerate(captured["taps"]) if t is not None},
            "pose_enc_iters": out["pose_enc_list"],
            "depth": out["depth"],
            "depth_conf": out["depth_conf"],
            "points": out["world_points"],
            "points_conf": out["world_points_conf"],
            "extrinsics": extri,
            "intrinsics": intri,
            "unprojected": torch.from_numpy(unprojected),
        }
        torch.save(record, args.out / f"{name}.pt")
        print(f"{name}: images {tuple(images.shape)} taps {sorted(record['taps'])} -> {args.out / (name + '.pt')}")


if __name__ == "__main__":
    main()
