"""Figures of what the model outputs, for IMC 2023 train scenes.

    python scripts/show_examples.py haiper/fountain heritage/dioscuri

Per scene, one forward pass over up to 24 images (for larger scenes, the first similarity window):
input photos, predicted depth and confidence, the predicted 3D point cloud, and predicted camera
positions against the ground truth (aligned with a similarity transform, seen from above).
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from eval_imc import build_predict  # noqa: E402

from ra import paths  # noqa: E402
from ra.chunking import plan_windows, similarity_order  # noqa: E402
from ra.data import imc2023  # noqa: E402
from ra.data.images import load_images  # noqa: E402
from ra.eval.imc_maa import ROTATION_THRESHOLDS, TRANSLATION_THRESHOLDS, score_scene  # noqa: E402
from ra.eval.pointmap_metrics import umeyama  # noqa: E402
from ra.geometry.camera import decode_pose  # noqa: E402


def centres(R, t):
    return -np.einsum("nji,nj->ni", R, t)


def main():
    labels = imc2023.train_labels()
    predict = build_predict(None)
    model = predict.model
    model.depth_head.frames_per_chunk = 4
    out_dir = Path(sys.argv[0]).resolve().parent.parent / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in sys.argv[1:]:
        key = tuple(name.split("/"))
        ims = list(labels[key])
        frames = load_images([imc2023.ROOT / "train" / im for im in ims])
        idx = plan_windows(similarity_order(predict.describe(frames)), 24, 8)[0]
        images = frames[idx]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(images.cuda())
        E, _ = decode_pose(out["pose_enc"][0].double(), images.shape[-2:])
        E = E.cpu().numpy()
        depth = out["depth"][0, ..., 0].float().cpu().numpy()
        dconf = out["depth_conf"][0].float().cpu().numpy()
        pts = out["points"][0].float().cpu().numpy()
        pconf = out["points_conf"][0].float().cpu().numpy()
        rgb = images.permute(0, 2, 3, 1).numpy()

        gt = {ims[i]: labels[key][ims[i]] for i in idx}
        pred = {ims[i]: (E[k, :, :3], E[k, :, 3]) for k, i in enumerate(idx)}
        score = score_scene(gt, pred, ROTATION_THRESHOLDS[key], TRANSLATION_THRESHOLDS[key])

        show = np.linspace(0, len(idx) - 1, 5).round().astype(int)
        fig = plt.figure(figsize=(17, 13))
        gs = fig.add_gridspec(4, 5, height_ratios=[1, 1, 1, 2.6], hspace=0.12, wspace=0.05)
        for c, k in enumerate(show):
            for r, (img, title, kw) in enumerate([
                (rgb[k], "input", {}),
                (depth[k], "depth", {"cmap": "turbo"}),
                (np.log(dconf[k]), "confidence (log)", {"cmap": "magma"}),
            ]):  # fmt: skip
                ax = fig.add_subplot(gs[r, c])
                ax.imshow(img, **kw)
                ax.set_xticks([]), ax.set_yticks([])
                if c == 0:
                    ax.set_ylabel(title, fontsize=12)

        # point cloud: confident pixels, in the first camera's frame (x right, y down, z forward)
        ax = fig.add_subplot(gs[3, :3], projection="3d")
        keep = pconf > np.quantile(pconf, 0.5)
        P, Ccol = pts[keep], rgb[keep]
        sel = np.random.default_rng(0).choice(len(P), min(80000, len(P)), replace=False)
        P, Ccol = P[sel], Ccol[sel]
        lo, hi = np.percentile(P, 2, 0), np.percentile(P, 98, 0)
        ok = np.all((P > lo) & (P < hi), 1)
        ax.scatter(P[ok, 0], P[ok, 2], -P[ok, 1], c=Ccol[ok], s=0.4, linewidths=0)
        cam = centres(E[:, :, :3], E[:, :, 3])
        ax.view_init(elev=20, azim=-75)
        ax.set_box_aspect(np.ptp(P[ok], 0)[[0, 2, 1]], zoom=1.3)
        ax.set_axis_off()
        ax.set_title(f"predicted point cloud ({len(idx)} images, most confident half of pixels)")

        # cameras seen from above: predicted, aligned to ground truth by a similarity transform
        ax = fig.add_subplot(gs[3, 3:])
        Rg = np.stack([gt[ims[i]][0] for i in idx])
        tg = np.stack([gt[ims[i]][1] for i in idx])
        cg = centres(Rg, tg)
        s, R, t = umeyama(cam, cg)
        cp = s * cam @ R.T + t
        dirs_g = Rg[:, 2]  # viewing directions in the world
        dirs_p = (E[:, 2, :3]) @ R.T
        mu = cg.mean(0)
        _, _, Vt = np.linalg.svd(cg - mu)
        axes = Vt[:2]  # the two directions the cameras spread along most
        g2, p2 = (cg - mu) @ axes.T, (cp - mu) @ axes.T
        L = 0.08 * np.ptp(g2, 0).max()
        for (c2, d, col, lab) in [(g2, dirs_g, "black", "ground truth"), (p2, dirs_p, "red", "predicted")]:
            d2 = d @ axes.T
            ax.quiver(c2[:, 0], c2[:, 1], d2[:, 0] * L, d2[:, 1] * L, color=col, angles="xy", scale_units="xy", scale=1, width=0.004)
            ax.scatter(c2[:, 0], c2[:, 1], c=col, s=18, label=lab)
        for a, b in zip(g2, p2):
            ax.plot([a[0], b[0]], [a[1], b[1]], color="gray", lw=0.6)
        ax.set_aspect("equal")
        ax.legend()
        ax.set_title(f"cameras from above (metres); mAA = {score['maa']:.2f} "
                     f"(rotation {score['maa_rot']:.2f}, translation {score['maa_trans']:.2f})")  # fmt: skip

        fig.suptitle(f"{name}: {len(idx)} of {len(ims)} images, one forward pass", fontsize=15, y=0.995)
        path = out_dir / f"example_{key[0]}_{key[1]}.png"
        fig.savefig(path, dpi=80, bbox_inches="tight")
        plt.close(fig)
        print(name, f"mAA={score['maa']:.3f}", "->", path, flush=True)


if __name__ == "__main__":
    main()
