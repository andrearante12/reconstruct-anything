"""Run the frozen model over groups of RGB-D frames and cache what the scale head trains on.

    python scripts/cache_scale_tokens.py tum freiburg1_desk freiburg1_room --groups 150
    python scripts/cache_scale_tokens.py tum --split train          # every sequence of a split, one at a time
    python scripts/cache_scale_tokens.py bag ~/ra_data/datasets/seh6040 --groups 300 --halves

Per group: the camera token and mean patch token of every frame (last trunk layer), the target log
scale (src/ra/scale.py) and a sample of (model depth, metric depth) pairs. TUM sequences are deleted
after caching unless --keep. Output: ~/ra_data/runs/scale/cache/<name>.npz
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from ra import paths
from ra.data import rgbd
from ra.data.images import load_images
from ra.scale import scale_target
from ra.weights import load_pretrained

MAX_FRAMES = 24
OUT = paths.RUNS / "scale" / "cache"


def cache_sequence(model, seq: rgbd.Sequence, name: str, frames: np.ndarray, n_groups: int, seed: int, bf16: bool):
    """`frames`: indices of the sequence this cache may draw from (all of it, or one half)."""
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    groups = rgbd.sample_groups(seq.stamps[frames], n_groups, rng)
    rows, t0 = [], time.time()
    for g in groups:
        idx = frames[g]
        images = load_images([seq.rgb[i] for i in idx]).cuda()
        gt = rgbd.load_depth([seq.depth[i] for i in idx], seq.depth_unit, images.shape[-2:]).cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            out = model(images, dense=("depth",))
        target = scale_target(out["depth"][0, ..., 0].float(), out["depth_conf"][0].float(), gt, seq.near, seq.far, generator=gen)
        if target is None:
            continue
        S = len(idx)
        pad = lambda a, fill: np.concatenate([a, np.full((MAX_FRAMES - S, *a.shape[1:]), fill, a.dtype)])  # noqa: E731
        rows.append({
            "camera": pad(out["camera_tokens"][0].float().cpu().numpy().astype(np.float16), 0),
            "patch": pad(out["patch_mean"][0].float().cpu().numpy().astype(np.float16), 0),
            "frames": pad(np.asarray(idx, np.int32), -1), "size": S,
            "log_scale": target["log_scale"], "frame_log_scale": pad(target["frame_log_scale"], np.nan),
            "pairs": target["pairs"], "valid_fraction": target["valid_fraction"],
        })  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{name}.npz", **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
    scales = np.exp([r["log_scale"] for r in rows])
    print(f"{name}: {len(rows)}/{len(groups)} groups from {len(frames)} frames, {time.time() - t0:.0f}s, "
          f"metres per unit: median {np.median(scales):.3f}, range {scales.min():.3f}-{scales.max():.3f}", flush=True)  # fmt: skip


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["tum", "bag"])
    p.add_argument("names", nargs="*", help="TUM sequence names, or one extracted bag folder")
    p.add_argument("--split", choices=list(rgbd.TUM_SPLITS), help="tum: every sequence of this split")
    p.add_argument("--groups", type=int, default=150)
    p.add_argument("--halves", action="store_true", help="bag: cache the first and second half of the run separately (_a, _b)")
    p.add_argument("--keep", action="store_true", help="tum: keep the downloaded sequence")
    p.add_argument("--bf16", action="store_true", help="bfloat16 autocast (default: float32)")
    p.add_argument("--redo", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    model = load_pretrained().cuda()
    if args.kind == "bag":
        seq = rgbd.bag_sequence(Path(args.names[0]))
        every = np.arange(len(seq))
        parts = {f"{seq.name}_a": every[: len(seq) // 2], f"{seq.name}_b": every[len(seq) // 2 :]} if args.halves else {seq.name: every}
        for k, (name, frames) in enumerate(parts.items()):
            cache_sequence(model, seq, name, frames, args.groups, args.seed + k, args.bf16)
        return
    for name in args.names or rgbd.TUM_SPLITS[args.split]:
        if (OUT / f"{name}.npz").exists() and not args.redo:
            print(name, "cached already")
            continue
        seq = rgbd.tum_sequence(name)
        cache_sequence(model, seq, name, np.arange(len(seq)), args.groups, args.seed, args.bf16)
        if not args.keep:
            rgbd.delete_sequence(seq)


if __name__ == "__main__":
    main()
