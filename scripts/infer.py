"""Photos in, metric 3D out: VGGT plus our scale estimator on a folder of images.

    python scripts/infer.py path/to/images --out runs_local/myscene
    python scripts/infer.py path/to/images --frames 16 --head camera

One forward pass over up to --frames images (evenly spaced through the folder, sorted by name). VGGT
gives depth and cameras in its own normalised unit; the scale estimator (src/ra/model/scale_head.py,
trained by scripts/train_scale_head.py) predicts metres per unit, and everything is multiplied by it.

Writes to --out:
    scene.npz   depth (S, H, W) in metres, depth_conf, extrinsics (S, 3, 4) with translations in metres
                (world = first camera, OpenCV axes), intrinsics (S, 3, 3) for the resized images,
                images (S, H, W, 3) uint8 as the model saw them, names, metres_per_unit
    points.ply  the most confident points, coloured, in metres

The estimator was trained on indoor Kinect recordings (TUM RGB-D, 0.7-4.3 m). Expect it to be
roughly right in rooms and unreliable outdoors or at long range.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from ra import paths
from ra.data.images import list_images, load_images
from ra.geometry.camera import decode_pose, unproject_depth
from ra.model.scale_head import ScaleHead
from ra.weights import load_pretrained


def pick(files: list, count: int) -> list:
    if len(files) <= count:
        return files
    return [files[round(k * (len(files) - 1) / (count - 1))] for k in range(count)]


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray):
    """Binary little-endian PLY with float32 positions and uint8 colours."""
    rows = np.empty(len(xyz), [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rows["x"], rows["y"], rows["z"] = xyz.T
    rows["r"], rows["g"], rows["b"] = rgb.T
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode())
        f.write(rows.tobytes())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("image_dir", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs_local/infer"))
    p.add_argument("--frames", type=int, default=24, help="images per forward pass (8 GB GPU: about 20)")
    p.add_argument("--head", choices=["camera+patch", "camera"], default="camera+patch",
                   help="which trained estimator to use (camera+patch was better on the robot run)")
    p.add_argument("--head-weights", type=Path, help="default: ~/ra_data/runs/scale/scale_head_<head>.pt")
    p.add_argument("--weights", type=Path, help="VGGT model.safetensors (default: under ~/ra_data/weights)")
    p.add_argument("--keep", type=float, default=0.5, help="share of points kept in points.ply, most confident first")
    p.add_argument("--max-points", type=int, default=2_000_000)
    args = p.parse_args()

    files = pick(list_images(args.image_dir), args.frames)
    if len(files) < 2:
        raise SystemExit(f"need at least 2 images in {args.image_dir}")

    # bfloat16 trunk on GPUs that support it (the estimator was trained on bfloat16 tokens); float16 otherwise
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    model = load_pretrained(args.weights, half_trunk=bf16).cuda()
    head_path = args.head_weights or paths.RUNS / "scale" / f"scale_head_{args.head}.pt"
    head = ScaleHead(2048 if args.head == "camera" else 4096).cuda()
    head.load_state_dict(torch.load(head_path, map_location="cuda"))
    head.eval()

    images = load_images(files)
    with torch.no_grad():
        with torch.autocast("cuda", dtype=dtype):
            out = model(images.cuda(), dense=("depth",))
        tokens = out["camera_tokens"].float()
        if args.head == "camera+patch":
            tokens = torch.cat([tokens, out["patch_mean"].float()], -1)
        scale = float(torch.exp(head(tokens))[0])

    hw = images.shape[-2:]
    E, K = decode_pose(out["pose_enc"][0].double(), hw)
    E[:, :, 3] *= scale  # translations to metres; rotations and intrinsics have no unit
    depth = out["depth"][0, ..., 0].double() * scale
    conf = out["depth_conf"][0].float()
    world = unproject_depth(depth, E, K)  # (S, H, W, 3) in metres

    rgb = (images.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / "scene.npz",
        depth=depth.float().cpu().numpy(), depth_conf=conf.cpu().numpy(),
        extrinsics=E.float().cpu().numpy(), intrinsics=K.float().cpu().numpy(),
        images=rgb, names=np.array([f.name for f in files]), metres_per_unit=scale,
    )  # fmt: skip

    c = conf.cpu().numpy()
    keep = c >= np.quantile(c, 1 - args.keep)
    xyz, col = world.float().cpu().numpy()[keep], rgb[keep]
    if len(xyz) > args.max_points:
        sel = np.random.default_rng(0).choice(len(xyz), args.max_points, replace=False)
        xyz, col = xyz[sel], col[sel]
    write_ply(args.out / "points.ply", xyz, col)

    d = depth.float().cpu().numpy()[keep]
    centres = -np.einsum("nji,nj->ni", E[:, :, :3].cpu().numpy(), E[:, :, 3].cpu().numpy())
    path = float(np.linalg.norm(np.diff(centres, axis=0), axis=1).sum())
    print(f"{len(files)} images at {hw[1]}x{hw[0]}, {torch.cuda.get_device_name()}")
    print(f"scale estimator ({args.head}): {scale:.3f} m per model unit")
    print(f"depth of confident pixels: median {np.median(d):.2f} m, 5-95% {np.percentile(d, 5):.2f}-{np.percentile(d, 95):.2f} m")
    print(f"camera path through the images in order: {path:.2f} m")
    print(f"-> {args.out / 'scene.npz'}, {args.out / 'points.ply'} ({len(xyz)} points)")


if __name__ == "__main__":
    main()
