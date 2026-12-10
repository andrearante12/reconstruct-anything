"""Download and convert ETH3D scenes (about 10 GB download in total, about 3 GB kept).

    python scripts/prepare_eth3d.py                # all 13 training scenes
    python scripts/prepare_eth3d.py pipes meadow   # some scenes

After converting each scene it runs a cross-view consistency check on the ground truth: 3D points taken
from one image are projected into another and their depth compared with that image's own ground truth.
If the pose, distortion or depth conventions were wrong, this would be far from zero.
"""

import sys

import numpy as np

from ra.data import eth3d


def cross_view_consistency(scene: str, max_pairs: int = 12) -> dict:
    stems = eth3d.scene_frames(scene)
    frames = [eth3d.load_frame(scene, s)[1] for s in stems[: max_pairs + 1]]
    rel = []
    for a, b in zip(frames[:-1], frames[1:]):
        pts = a["points"][a["valid"]].astype(np.float64)
        R, t, K = b["extrinsics"][:, :3], b["extrinsics"][:, 3], b["intrinsics"]
        cam = pts @ R.T + t
        z = cam[:, 2]
        front = z > 1e-6
        uv = cam[front] @ K.T
        u = np.round(uv[:, 0] / uv[:, 2]).astype(int)
        v = np.round(uv[:, 1] / uv[:, 2]).astype(int)
        h, w = b["valid"].shape
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        u, v, z_proj = u[ok], v[ok], z[front][ok]
        hit = b["valid"][v, u]
        z_b = (b["points"][v, u].astype(np.float64) @ R.T + t)[:, 2]
        rel.append(np.abs(z_proj[hit] - z_b[hit]) / z_b[hit])
    rel = np.concatenate(rel) if rel else np.array([np.nan])
    return {"median_rel_depth_diff": float(np.median(rel)), "within_1pct": float((rel < 0.01).mean()), "n": int(rel.size)}


def main():
    scenes = sys.argv[1:] or eth3d.SCENES
    for scene in scenes:
        info = eth3d.prepare_scene(scene)
        info.update(cross_view_consistency(scene))
        print(info, flush=True)


if __name__ == "__main__":
    main()
