"""Camera pose AUC on CO3Dv2 (target T1 in docs/targets.md).

    python scripts/eval_co3d.py                    # our model, seed 0, quick protocol (<= 10 sequences/category)
    python scripts/eval_co3d.py --impl official    # the reference model through the same pipeline

Images are fetched on first use; only the frames the chosen seed selects are downloaded.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from ra import paths
from ra.data import co3d
from ra.data.images import load_images
from ra.eval.pose_auc import relative_pose_errors, summarise
from ra.geometry.camera import decode_pose


def build_model(impl: str, ref: Path):
    """Returns a function images (S, 3, H, W) on GPU -> pose encoding (S, 9)."""
    if impl == "ours":
        from ra.weights import load_pretrained

        model = load_pretrained(half_trunk=True).cuda()
        return lambda images: model.predict_cameras(images)[0]
    sys.path.insert(0, str(ref))
    from vggt.models.vggt import VGGT

    model = VGGT.from_pretrained(str(paths.WEIGHTS / "VGGT-1B")).eval()
    model.track_head = model.depth_head = model.point_head = None
    model.aggregator.to(torch.bfloat16)
    model.cuda()
    return lambda images: model(images)["pose_enc"][0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--impl", choices=["ours", "official"], default="ours")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--full", action="store_true", help="all test sequences instead of at most 10 per category")
    p.add_argument("--ref", type=Path, default=Path.home() / "ra_ref" / "vggt")
    p.add_argument("--limit", type=int, help="only the first N scenes (for a quick check)")
    args = p.parse_args()

    manifest = co3d.load_manifest(args.seed, fast=not args.full)
    if args.limit:
        manifest = manifest[: args.limit]
    stats = co3d.fetch_images(manifest)
    print(f"scenes={len(manifest)} fetch={ {k: v for k, v in stats.items() if k != 'missing'} }")
    if stats["missing"]:
        raise SystemExit(f"{len(stats['missing'])} images could not be fetched, e.g. {stats['missing'][:3]}")

    predict = build_model(args.impl, args.ref)
    per_category, per_scene = {}, []
    t0 = time.time()
    for n, scene in enumerate(manifest):
        images = load_images([co3d.ROOT / f for f in scene["files"]]).cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            pose_enc = predict(images)
        pred, _ = decode_pose(pose_enc.double().cpu(), images.shape[-2:])
        rot, trans = relative_pose_errors(pred, torch.tensor(scene["extrinsics"]))
        r, t = per_category.setdefault(scene["category"], ([], []))
        r.extend(rot)
        t.extend(trans)
        per_scene.append(
            {"category": scene["category"], "sequence": scene["sequence"], "rot_deg": rot.tolist(), "trans_deg": trans.tolist()}
        )
        if (n + 1) % 25 == 0:
            print(f"  {n + 1}/{len(manifest)} scenes, {time.time() - t0:.0f}s", flush=True)

    import numpy as np

    result = summarise({c: (np.array(r), np.array(t)) for c, (r, t) in per_category.items()})
    result.update(impl=args.impl, seed=args.seed, protocol="full" if args.full else "fast", scenes=len(manifest))
    result["per_scene"] = per_scene

    out = paths.RUNS / "co3d" / f"{args.impl}_seed{args.seed}_{result['protocol']}{'_limit' + str(args.limit) if args.limit else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result))
    print(" ".join(f"{k}={100 * v:.2f}" for k, v in result["mean"].items()), f"-> {out}")


if __name__ == "__main__":
    main()
