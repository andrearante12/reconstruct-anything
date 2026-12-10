"""Run VGGT on a folder of images and report shapes, timing and peak GPU memory.

--impl ours      our reimplementation (default)
--impl official  the reference code in ~/ra_ref/vggt, for comparison only

    python scripts/run_model.py ~/ra_ref/vggt/examples/kitchen/images --frames 16 --half-trunk
"""

import argparse
import sys
import time
from pathlib import Path

import torch

from ra import paths
from ra.data.images import list_images, load_images


def build(args):
    """Returns a function images -> dict with pose_enc, depth, points (+ confidences)."""
    if args.impl == "ours":
        from ra.weights import load_pretrained

        model = load_pretrained(half_trunk=args.half_trunk).cuda()
        return model, lambda images: model(images)

    sys.path.insert(0, str(args.ref))
    from vggt.models.vggt import VGGT

    model = VGGT.from_pretrained(str(paths.WEIGHTS / "VGGT-1B")).eval()
    model.track_head = None
    if args.half_trunk:
        model.aggregator.to(torch.bfloat16)
    model.cuda()

    def run(images):
        out = model(images)
        return {
            "pose_enc": out["pose_enc"],
            "depth": out["depth"],
            "depth_conf": out["depth_conf"],
            "points": out["world_points"],
            "points_conf": out["world_points_conf"],
        }

    return model, run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("image_dir", type=Path)
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--impl", choices=["ours", "official"], default="ours")
    p.add_argument("--ref", type=Path, default=Path.home() / "ra_ref" / "vggt")
    p.add_argument("--half-trunk", action="store_true", help="store trunk weights in bfloat16 (needed on 8 GB)")
    p.add_argument("--save", type=Path, help="write the outputs to this .pt file")
    args = p.parse_args()

    images = load_images(list_images(args.image_dir)[: args.frames]).cuda()
    model, run = build(args)
    n_params = sum(t.numel() for t in model.parameters())
    print(f"impl={args.impl} params={n_params / 1e6:.0f}M weights_on_gpu={torch.cuda.memory_allocated() / 2**30:.2f}GiB")

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = run(images)
    torch.cuda.synchronize()
    dt = time.time() - t0

    print(f"frames={images.shape[0]} input={tuple(images.shape)}")
    for k, v in out.items():
        if torch.is_tensor(v):
            print(f"  {k:12s} {tuple(v.shape)} {v.dtype}")
    print(f"forward={dt:.2f}s peak_gpu={torch.cuda.max_memory_allocated() / 2**30:.2f}GiB")
    if args.save:
        torch.save({k: v.float().cpu() for k, v in out.items() if torch.is_tensor(v)}, args.save)


if __name__ == "__main__":
    main()
