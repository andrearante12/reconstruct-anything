"""Zero-shot check of the scale heads on ETH3D (laser-scanned ground truth in metres)."""
import json, numpy as np, torch
from ra import paths
from ra.data import eth3d
from ra.data.images import load_images
from ra.model.scale_head import ScaleHead
from ra.scale import scale_target, scale_metrics
from ra.weights import load_pretrained

OUTDOOR = {"courtyard", "electro", "facade", "meadow", "playground", "terrace"}
model = load_pretrained().cuda()
heads = {}
for kind, dim in (("camera", 2048), ("camera+patch", 4096)):
    h = ScaleHead(dim).cuda(); h.load_state_dict(torch.load(paths.RUNS / "scale" / f"scale_head_{kind}.pt")); heads[kind] = h.eval()
from ra.data.rgbd import TUM_SPLITS
CONST = float(np.median(np.concatenate([np.load(paths.RUNS / "scale" / "cache" / f"{n}.npz")["log_scale"] for n in TUM_SPLITS["train"] if (paths.RUNS / "scale" / "cache" / f"{n}.npz").exists()])))
print("training-median constant m/unit %.3f" % np.exp(CONST))
rows = []
for scene in eth3d.SCENES:
    stems = eth3d.scene_frames(scene)
    for seed in range(4):
        rng = np.random.default_rng(seed); gen = torch.Generator().manual_seed(seed)
        chosen = [stems[i] for i in sorted(rng.choice(len(stems), min(16, len(stems)), replace=False))]
        loaded = [eth3d.load_frame(scene, s) for s in chosen]
        images = load_images([p for p, _ in loaded]).cuda()
        gt = np.stack([(g["points"] @ g["extrinsics"][:, :3].T + g["extrinsics"][:, 3])[..., 2] * g["valid"] for _, g in loaded])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(images, dense=("depth",))
        t = scale_target(out["depth"][0, ..., 0].float().cpu(), out["depth_conf"][0].float().cpu(), torch.from_numpy(np.nan_to_num(gt)).float(), 0.1, 200.0, generator=gen)
        cam, pm = out["camera_tokens"].float(), out["patch_mean"].float()
        with torch.no_grad():
            pred = {"camera": float(heads["camera"](cam)), "camera+patch": float(heads["camera+patch"](torch.cat([cam, pm], -1)))}
        rows.append({"scene": scene, "seed": seed, "target": t["log_scale"], "pairs": t["pairs"].tolist(), **pred,
                     "gt_median_m": float(np.median(t["pairs"][1]))})
        print(scene, seed, "true m/unit %.2f" % np.exp(t["log_scale"]), "cam %.2f" % np.exp(pred["camera"]), "cam+patch %.2f" % np.exp(pred["camera+patch"]), "median depth %.1f m" % rows[-1]["gt_median_m"], flush=True)
json.dump(rows, open(paths.RUNS / "scale" / "eth3d_rows.json", "w"))
tg = np.array([r["target"] for r in rows]); pairs = np.array([r["pairs"] for r in rows]); out_mask = np.array([r["scene"] in OUTDOOR for r in rows])
for name, m in (("all", np.ones(len(rows), bool)), ("indoor", ~out_mask), ("outdoor", out_mask)):
    for kind in ("camera", "camera+patch", "constant"):
        p = np.full(len(rows), CONST) if kind == "constant" else np.array([r[kind] for r in rows])
        s = scale_metrics(p[m], tg[m], pairs[m])
        print(f"{name:8s}{kind:14s} scale err median {s['scale_err_median']:.3f} within25 {s['within_25']:.2f} absrel {s['abs_rel']:.3f} oracle {s['oracle_abs_rel']:.3f} n={s['groups']}")
