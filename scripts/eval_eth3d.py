"""Point-map accuracy on ETH3D (target T2 in docs/targets.md).

    python scripts/eval_eth3d.py --seeds 0 1 2 3 4
    python scripts/eval_eth3d.py --impl official --seeds 0

Per scene: draw 10 frames at random, predict, keep pixels with ground truth, align the predicted cloud
to the ground truth with a similarity transform (Umeyama) fitted on the per-pixel correspondences, and
measure accuracy / completeness in metres. Two predictions are scored: the point-map head, and depth
unprojected with the predicted cameras.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from ra import paths
from ra.data import eth3d
from ra.data.images import load_images
from ra.eval.pointmap_metrics import evaluate_pointmap
from ra.geometry.camera import decode_pose, unproject_depth


def build_model(impl: str, ref: Path):
    """Returns a function images (S, 3, H, W) -> (pose_enc (S, 9), depth (S, H, W), points (S, H, W, 3))."""
    if impl == "ours":
        from ra.weights import load_pretrained

        model = load_pretrained(half_trunk=True).cuda()

        def run(images):
            out = model(images)
            return out["pose_enc"][0], out["depth"][0, ..., 0], out["points"][0]

        return run
    sys.path.insert(0, str(ref))
    from vggt.models.vggt import VGGT

    model = VGGT.from_pretrained(str(paths.WEIGHTS / "VGGT-1B")).eval()
    model.track_head = None
    model.aggregator.to(torch.bfloat16)
    model.cuda()

    def run(images):
        out = model(images)
        return out["pose_enc"][0], out["depth"][0, ..., 0], out["world_points"][0]

    return run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--impl", choices=["ours", "official"], default="ours")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--frames", type=int, default=10)
    p.add_argument("--scenes", nargs="+", default=eth3d.SCENES)
    p.add_argument("--ref", type=Path, default=Path.home() / "ra_ref" / "vggt")
    args = p.parse_args()

    run = build_model(args.impl, args.ref)
    results = []
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        for scene in args.scenes:
            stems = eth3d.scene_frames(scene)
            chosen = [stems[i] for i in rng.choice(len(stems), args.frames, replace=False)]
            loaded = [eth3d.load_frame(scene, s) for s in chosen]
            images = load_images([path for path, _ in loaded]).cuda()
            gt = np.stack([g["points"] for _, g in loaded])
            valid = np.stack([g["valid"] for _, g in loaded])
            assert images.shape[-2:] == gt.shape[1:3], (images.shape, gt.shape)

            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                pose_enc, depth, points = run(images)
            E, K = decode_pose(pose_enc.float(), images.shape[-2:])
            from_depth = unproject_depth(depth.float(), E, K)

            row = {"seed": seed, "scene": scene, "frames": chosen, "points": int(valid.sum())}
            row["point_head"] = evaluate_pointmap(points.float().cpu().numpy()[valid], gt[valid])
            row["depth_cam"] = evaluate_pointmap(from_depth.cpu().numpy()[valid], gt[valid])
            results.append(row)
            print(
                f"seed {seed} {scene:14s} point {row['point_head']['acc']:.3f}/{row['point_head']['comp']:.3f}/{row['point_head']['overall']:.3f}"
                f"  depth+cam {row['depth_cam']['acc']:.3f}/{row['depth_cam']['comp']:.3f}/{row['depth_cam']['overall']:.3f}",
                flush=True,
            )

    summary = {}
    for variant in ("point_head", "depth_cam"):
        per_seed = {
            m: [np.mean([r[variant][m] for r in results if r["seed"] == s]) for s in args.seeds]
            for m in ("acc", "comp", "overall", "pointwise")
        }
        summary[variant] = {m: {"mean": float(np.mean(v)), "std": float(np.std(v))} for m, v in per_seed.items()}
        print(variant, " ".join(f"{m}={summary[variant][m]['mean']:.3f}+-{summary[variant][m]['std']:.3f}" for m in per_seed))

    out = paths.RUNS / "eth3d" / f"{args.impl}_seeds{'-'.join(map(str, args.seeds))}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"impl": args.impl, "seeds": args.seeds, "frames": args.frames, "summary": summary, "rows": results}))
    print("->", out)


if __name__ == "__main__":
    main()
