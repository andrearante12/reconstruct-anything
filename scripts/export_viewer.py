"""Build a self-contained 3D viewer (one HTML file, works offline) of the model's output on IMC 2023 scenes.

    python scripts/export_viewer.py haiper/fountain urban/kyiv-puppet-theater heritage/dioscuri --out viewer.html
    python scripts/export_viewer.py haiper/fountain --frames SEH6040=runs_local/seh6040/rgb   # plus a robot run

Per scene: one forward pass over up to 24 images (larger scenes: the first similarity window). The file
holds the most confident points of the predicted point map (quantised to 16 bits), predicted camera
frustums with the input image each one saw, and ground-truth frustums aligned to the prediction by a
similarity transform.
three.js is embedded from ~/ra_data/vendor (three@0.160.0 from jsDelivr).
"""

import argparse
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from eval_imc import build_predict  # noqa: E402

from ra import paths  # noqa: E402
from ra.chunking import plan_windows, similarity_order  # noqa: E402
from ra.data import imc2023  # noqa: E402
from ra.data.images import load_images  # noqa: E402
from ra.eval.imc_maa import ROTATION_THRESHOLDS, TRANSLATION_THRESHOLDS, score_scene  # noqa: E402
from ra.eval.pointmap_metrics import umeyama  # noqa: E402
from ra.geometry.camera import decode_pose  # noqa: E402

FLIP = np.array([1.0, -1.0, -1.0])  # OpenCV (y down, z forward) -> three.js (y up, z backward)
TEMPLATE = Path(__file__).resolve().parent.parent / "viewer" / "template.html"


def b64(a) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def frustum(R, C, K, hw, size):
    """World-to-camera rotation R, centre C, intrinsics K -> 5 points (centre + 4 corners), three.js axes."""
    H, W = hw
    corners = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
    rays = np.c_[(corners[:, 0] - K[0, 2]) / K[0, 0], (corners[:, 1] - K[1, 2]) / K[1, 1], np.ones(4)]
    rays *= size / np.linalg.norm(rays, axis=1, keepdims=True).mean()
    pts = np.r_[C[None], C + rays @ R]  # camera -> world: R^T x, as row vectors x @ R
    return (pts * FLIP).round(5).tolist()


def jpeg(img: torch.Tensor, quality: int = 82) -> str:
    """The image exactly as the model saw it (518 px wide, cropped/padded), as base64 JPEG."""
    a = (img.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def camera_entry(R, C, K, hw, size, image, name):
    """Everything the viewer needs for one predicted camera, in three.js axes."""
    H, W = hw
    return {
        "frustum": frustum(R, C, K, hw, size),
        "centre": (C * FLIP).round(5).tolist(),
        "forward": (R[2] * FLIP).round(5).tolist(),  # camera z axis in the world
        "up": (-R[1] * FLIP).round(5).tolist(),  # camera -y axis in the world
        "fov": float(np.degrees(2 * np.arctan(H / 2 / K[1, 1]))),
        "aspect": W / H,
        "image": jpeg(image),
        "name": name,
    }


def export_scene(name, labels, predict, max_points):
    """An IMC 2023 train scene: scored against its ground-truth poses."""
    key = tuple(name.split("/"))
    ims = list(labels[key])
    frames = load_images([imc2023.ROOT / "train" / im for im in ims])
    idx = plan_windows(similarity_order(predict.describe(frames)), 24, 8)[0]
    gt = {ims[i]: labels[key][ims[i]] for i in idx}
    label = key[1].split("-")[0].capitalize()
    return scene_entry(name, label, frames[idx], [ims[i] for i in idx], len(ims), predict, max_points,
                       gt, (ROTATION_THRESHOLDS[key], TRANSLATION_THRESHOLDS[key]))  # fmt: skip


def export_frames(spec, predict, max_points, count=24):
    """LABEL=DIR: a folder of frames with no ground truth (e.g. a robot run), `count` of them evenly spaced."""
    label, folder = spec.split("=", 1)
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    pick = [files[round(k * (len(files) - 1) / (count - 1))] for k in range(min(count, len(files)))]
    return scene_entry(label, label, load_images(pick), [str(p) for p in pick], len(files), predict, max_points)


def scene_entry(name, label, images, ims, total, predict, max_points, gt=None, thresholds=None):
    """One forward pass over `images` (paths `ims`); scored and with ground-truth frustums when `gt` is given."""
    idx = range(len(ims))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = predict.model(images.cuda(), dense=("points",))
    hw = images.shape[-2:]
    E, K = decode_pose(out["pose_enc"][0].double(), hw)
    E, K = E.cpu().numpy(), K.cpu().numpy()
    pts = out["points"][0].float().cpu().numpy()
    conf = out["points_conf"][0].float().cpu().numpy()
    rgb = images.permute(0, 2, 3, 1).numpy()

    score = {"maa": None, "maa_rot": None, "maa_trans": None}
    if gt is not None:
        score = score_scene(gt, {ims[i]: (E[i, :, :3], E[i, :, 3]) for i in idx}, *thresholds)

    # points: most confident half, outliers trimmed, random subset
    keep = conf > np.quantile(conf, 0.5)
    P, C = pts[keep], rgb[keep]
    lo, hi = np.percentile(P, 1, 0), np.percentile(P, 99, 0)
    ok = np.all((P >= lo) & (P <= hi), 1)
    P, C = P[ok], C[ok]
    sel = np.random.default_rng(0).choice(len(P), min(max_points, len(P)), replace=False)
    P, C = P[sel] * FLIP, (C[sel] * 255).round().astype(np.uint8)
    bmin, bmax = P.min(0), P.max(0)
    q = np.round((P - bmin) / (bmax - bmin) * 65535).astype(np.uint16)
    target = np.median(P, 0)
    extent = float(np.linalg.norm(np.percentile(P, 95, 0) - np.percentile(P, 5, 0)))

    # cameras
    Rp, tp = E[:, :, :3], E[:, :, 3]
    Cp = -np.einsum("nji,nj->ni", Rp, tp)
    size = 0.06 * extent
    cams = [camera_entry(Rp[i], Cp[i], K[i], hw, size, images[i], Path(ims[i]).name) for i in idx]
    gt_cams = []
    if gt is not None:
        Rg = np.stack([gt[ims[i]][0] for i in idx])
        tg = np.stack([gt[ims[i]][1] for i in idx])
        Cg = -np.einsum("nji,nj->ni", Rg, tg)
        s, R, t = umeyama(Cg, Cp)  # ground truth -> prediction frame
        gt_cams = [frustum(Rg[i] @ R.T, s * R @ Cg[i] + t, K[i], hw, size) for i in idx]

    # initial view: from just behind and above the first camera, looking at the cloud
    up = (-Rp[:, 1, :].mean(0)) * FLIP
    up /= np.linalg.norm(up)
    c0 = Cp[0] * FLIP
    back = c0 - target
    view = c0 + 0.35 * back + 0.15 * extent * up

    maa = "no ground truth" if score["maa"] is None else f"mAA={score['maa']:.3f}"
    print(f"{name}: {len(idx)}/{total} images, {len(P)} points, {maa}", flush=True)
    return {
        "name": name, "label": label, "images_used": len(idx), "images_total": total,
        "maa": score["maa"], "maa_rot": score["maa_rot"], "maa_trans": score["maa_trans"],
        "n": len(P), "pos": b64(q), "col": b64(C), "bmin": bmin.tolist(), "bmax": bmax.tolist(),
        "extent": extent, "target": target.tolist(), "up": up.tolist(), "view": view.tolist(),
        "cams": cams, "gt_cams": gt_cams,
    }  # fmt: skip


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scenes", nargs="*", help="IMC 2023 train scenes, e.g. haiper/fountain")
    p.add_argument("--frames", action="append", default=[], metavar="LABEL=DIR",
                   help="also a folder of frames without ground truth, e.g. SEH6040=runs_local/seh6040/rgb")
    p.add_argument("--out", type=Path, default=paths.RUNS / "viewer" / "index.html")
    p.add_argument("--points", type=int, default=200000, help="points per scene")
    args = p.parse_args()

    labels = imc2023.train_labels()
    predict = build_predict(None)
    data = [export_scene(name, labels, predict, args.points) for name in args.scenes]
    data += [export_frames(spec, predict, args.points) for spec in args.frames]

    vendor = paths.DATA / "vendor"
    html = TEMPLATE.read_text()
    html = html.replace("__THREE__", base64.b64encode((vendor / "three.module.min.js").read_bytes()).decode())
    html = html.replace("__ORBIT__", base64.b64encode((vendor / "OrbitControls.js").read_bytes()).decode())
    html = html.replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html)
    print(f"-> {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
