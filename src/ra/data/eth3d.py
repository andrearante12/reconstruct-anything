"""ETH3D high-resolution multi-view training scenes, prepared for point-map evaluation.

ETH3D gives ground-truth depth for the original photos, which have lens distortion (COLMAP's
THIN_PRISM_FISHEYE model). The model assumes a pinhole camera, so `prepare_scene` produces, per photo:

- an undistorted image (pinhole camera with the original focal lengths and principal point);
- a ground-truth 3D point for every pixel of the model-resolution image, in the scene's world frame.

Both are made with the same forward distortion function (pinhole ray -> pixel in the original photo),
so no numerical inversion of the lens model is needed. The ground-truth depth already has ETH3D's
occlusion reasoning and image masks applied; pixels without depth are infinite and become invalid here.
"""

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .. import paths

ROOT = paths.DATASETS / "eth3d"
URL = "https://www.eth3d.net/data/{}"

# fmt: off
SCENES = ["courtyard", "delivery_area", "electro", "facade", "kicker", "meadow", "office", "pipes",
          "playground", "relief", "relief_2", "terrace", "terrains"]
# fmt: on

MODEL_WIDTH, PATCH = 518, 14


def model_hw(height: int, width: int) -> tuple:
    """Image size after ra.data.images.load_images (width 518, height rounded to a multiple of 14)."""
    return round(height * (MODEL_WIDTH / width) / PATCH) * PATCH, MODEL_WIDTH


def read_colmap(calib_dir: Path) -> tuple:
    """Returns ({camera id: (model, width, height, params)}, [(name, R (3,3), t (3,), camera id)]).

    Poses are world-to-camera: x_cam = R @ x_world + t.
    """
    cameras = {}
    for line in (calib_dir / "cameras.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            p = line.split()
            cameras[int(p[0])] = (p[1], int(p[2]), int(p[3]), np.array(p[4:], dtype=np.float64))
    images = []
    lines = [l for l in (calib_dir / "images.txt").read_text().splitlines() if not l.startswith("#")]
    for line in lines[0::2]:  # every second line lists 2D keypoints, which we do not need
        p = line.split()
        w, x, y, z = map(float, p[1:5])
        R = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        images.append((Path(p[9]).name, R, np.array(p[5:8], dtype=np.float64), int(p[8])))
    return cameras, sorted(images, key=lambda im: im[0])


def thin_prism_fisheye(x: np.ndarray, y: np.ndarray, params: np.ndarray) -> tuple:
    """Project normalised pinhole coordinates (x/z, y/z) to pixel coordinates in the original photo.

    COLMAP's THIN_PRISM_FISHEYE: params = fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, sx1, sy1.
    Pixel coordinates follow COLMAP: the centre of the top-left pixel is (0.5, 0.5).
    """
    fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, sx1, sy1 = params
    r = np.sqrt(x * x + y * y)
    scale = np.where(r > 1e-8, np.arctan(r) / np.maximum(r, 1e-8), 1.0)  # equidistant fisheye
    u, v = x * scale, y * scale
    u2, v2, uv = u * u, v * v, u * v
    r2 = u2 + v2
    radial = r2 * (k1 + r2 * (k2 + r2 * (k3 + r2 * k4)))
    du = u * radial + 2 * p1 * uv + p2 * (r2 + 2 * u2) + sx1 * r2
    dv = v * radial + 2 * p2 * uv + p1 * (r2 + 2 * v2) + sy1 * r2
    return fx * (u + du) + cx, fy * (v + dv) + cy


def undistort_image(image: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Resample a photo to the pinhole camera (fx, fy, cx, cy) at the same resolution."""
    h, w = image.shape[:2]
    fx, fy, cx, cy = params[:4]
    us, vs = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    px, py = thin_prism_fisheye((us - cx) / fx, (vs - cy) / fy, params)
    return cv2.remap(image, (px - 0.5).astype(np.float32), (py - 0.5).astype(np.float32), cv2.INTER_LINEAR)


def ground_truth_points(depth: np.ndarray, params: np.ndarray, R: np.ndarray, t: np.ndarray, samples: int = 4) -> tuple:
    """World-frame 3D point for every pixel of the undistorted, model-resolution image.

    depth: (H, W) float32 for the original photo, infinite where unknown. Each model pixel covers many
    photo pixels, so we look up a samples x samples grid inside it and take the median valid depth.
    Returns (points (h, w, 3) float32, valid (h, w) bool).
    """
    H, W = depth.shape
    h, w = model_hw(H, W)
    fx, fy, cx, cy = params[:4]
    offsets = (np.arange(samples) + 0.5) / samples
    # sub-pixel sample positions in undistorted full-resolution coordinates
    xs = ((np.arange(w)[:, None] + offsets[None, :]) * (W / w)).reshape(-1)  # (w * samples,)
    ys = ((np.arange(h)[:, None] + offsets[None, :]) * (H / h)).reshape(-1)
    gx, gy = np.meshgrid(xs, ys)
    px, py = thin_prism_fisheye((gx - cx) / fx, (gy - cy) / fy, params)
    ix, iy = np.floor(px).astype(np.int64), np.floor(py).astype(np.int64)
    inside = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    z = np.full(gx.shape, np.nan, dtype=np.float32)
    z[inside] = depth[iy[inside], ix[inside]]
    z[~np.isfinite(z) | (z <= 0)] = np.nan
    z = z.reshape(h, samples, w, samples).transpose(0, 2, 1, 3).reshape(h, w, -1)
    valid = np.isfinite(z).any(-1)
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            z = np.nanmedian(z, axis=-1)

    # pixel centres of the model-resolution image, as rays of the undistorted pinhole camera
    cu, cv_ = np.meshgrid((np.arange(w) + 0.5) * (W / w), (np.arange(h) + 0.5) * (H / h))
    cam = np.stack([(cu - cx) / fx * z, (cv_ - cy) / fy * z, z], axis=-1)  # depth is along the optical axis
    world = (cam - t) @ R  # R^T (x_cam - t), written for row vectors
    world[~valid] = 0
    return world.astype(np.float32), valid


def model_intrinsics(params: np.ndarray, height: int, width: int) -> np.ndarray:
    """Pinhole intrinsics of the undistorted image after resizing to model resolution (pixel index units)."""
    h, w = model_hw(height, width)
    fx, fy, cx, cy = params[:4]
    return np.array([[fx * w / width, 0, cx * w / width - 0.5], [0, fy * h / height, cy * h / height - 0.5], [0, 0, 1]])


def _download(name: str) -> Path:
    target = ROOT / "raw" / name
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".part")
        subprocess.run(["curl", "-sfL", "--retry", "5", "--retry-delay", "5", "-o", str(tmp), URL.format(name)], check=True)
        tmp.rename(target)
    return target


def prepare_scene(scene: str, keep_archives: bool = False) -> dict:
    """Download, undistort and convert one scene. Idempotent. Returns a small summary."""
    import py7zr

    out = ROOT / "prepared" / scene
    if (out / "done").exists():
        return {"scene": scene, "skipped": True}
    work = ROOT / "work" / scene
    shutil.rmtree(work, ignore_errors=True)
    archives = [_download(f"{scene}_dslr_jpg.7z"), _download(f"{scene}_dslr_depth.7z")]
    for archive in archives:
        with py7zr.SevenZipFile(archive) as z:
            z.extractall(work)

    base = work / scene
    cameras, images = read_colmap(base / "dslr_calibration_jpg")
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "gt").mkdir(exist_ok=True)
    valid_fraction = []
    for name, R, t, camera_id in images:
        model, width, height, params = cameras[camera_id]
        if model != "THIN_PRISM_FISHEYE":
            raise ValueError(f"unexpected camera model {model}")
        depth_file = base / "ground_truth_depth" / "dslr_images" / name
        if not depth_file.exists():
            continue
        photo = cv2.imread(str(base / "images" / "dslr_images" / name), cv2.IMREAD_COLOR)
        cv2.imwrite(str(out / "images" / name), undistort_image(photo, params), [cv2.IMWRITE_JPEG_QUALITY, 95])
        depth = np.fromfile(depth_file, dtype="<f4").reshape(height, width)
        points, valid = ground_truth_points(depth, params, R, t)
        np.savez_compressed(
            out / "gt" / (Path(name).stem + ".npz"),
            points=points,
            valid=valid,
            extrinsics=np.hstack([R, t[:, None]]),
            intrinsics=model_intrinsics(params, height, width),
        )
        valid_fraction.append(float(valid.mean()))
    shutil.rmtree(work)
    if not keep_archives:
        for archive in archives:
            archive.unlink()
    (out / "done").write_text("ok")
    return {"scene": scene, "images": len(valid_fraction), "valid_fraction": float(np.mean(valid_fraction))}


def scene_frames(scene: str) -> list:
    """Sorted image names (stems) available for a prepared scene."""
    return sorted(p.stem for p in (ROOT / "prepared" / scene / "gt").glob("*.npz"))


def load_frame(scene: str, stem: str) -> tuple:
    """Returns (image path, dict with points, valid, extrinsics, intrinsics)."""
    base = ROOT / "prepared" / scene
    return base / "images" / f"{stem}.JPG", dict(np.load(base / "gt" / f"{stem}.npz"))
