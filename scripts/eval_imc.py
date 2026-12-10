"""Kaggle Image Matching Challenge 2023: camera poses for every image in a scene, scored by mAA.

    python scripts/eval_imc.py                           # train split, scored locally
    python scripts/eval_imc.py --chunk 24 --anchors 6    # chunking settings (defaults shown)
    python scripts/eval_imc.py --split test --data /kaggle/input/image-matching-challenge-2023 --submission submission.csv

Scenes with more than --chunk images are reconstructed in chunks that share anchor frames (src/ra/chunking.py).
"""

import argparse
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import json
import time
from pathlib import Path

import numpy as np
import torch

from ra import paths
from ra.chunking import reconstruct, reconstruct_windows, similarity_order
from ra.data import imc2023
from ra.data.images import load_images
from ra.geometry.camera import decode_pose


def build_predict(weights: Path | None):
    """bfloat16 on GPUs that support it (weights stored in bfloat16 to fit 8 GB); otherwise float16
    autocast over float32 weights (Kaggle's T4 and P100 have no bfloat16, but 16 GB)."""
    from ra.weights import load_pretrained

    bf16 = torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    model = load_pretrained(weights, half_trunk=bf16).cuda()
    model.point_head.frames_per_chunk = 4  # the dense head's activations dominate memory at 518 x 518
    print(f"{torch.cuda.get_device_name()}: autocast {dtype}, trunk weights {'bfloat16' if bf16 else 'float32'}")

    def predict(images):
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
            out = model(images.cuda(), dense=("points",))
        E, _ = decode_pose(out["pose_enc"][0].double(), images.shape[-2:])
        result = E.cpu().numpy(), out["points"][0].float().cpu().numpy(), out["points_conf"][0].float().cpu().numpy()
        peak.append(torch.cuda.max_memory_allocated() / 2**30)
        return result

    predict.peak = peak = []

    def describe(images, batch: int = 16):
        """Global descriptors (S, D): mean of the encoder's patch tokens, L2-normalised."""
        out = []
        for i in range(0, len(images), batch):
            x = images[i : i + batch].cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                tokens = model.trunk.patch_encoder((x - model.trunk.mean) / model.trunk.std)
            out.append(torch.nn.functional.normalize(tokens.float().mean(1), dim=-1).cpu())
        return torch.cat(out).numpy()

    predict.describe = describe
    predict.model = model

    return predict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["train", "test"], default="train")
    p.add_argument("--data", type=Path, default=imc2023.ROOT)
    p.add_argument("--weights", type=Path, help="model.safetensors (default: the one under ~/ra_data/weights)")
    p.add_argument("--chunk", type=int, default=24)
    p.add_argument("--method", choices=["windows", "anchors"], default="windows")
    p.add_argument("--anchors", type=int, default=6, help="anchor frames shared by every chunk (--method anchors)")
    p.add_argument("--overlap", type=int, default=8, help="frames shared by consecutive windows (--method windows)")
    p.add_argument("--scenes", nargs="+", help="dataset/scene names to run, e.g. haiper/bike")
    p.add_argument("--submission", type=Path, help="also write a submission CSV here")
    args = p.parse_args()

    if args.split == "train":
        labels = imc2023.train_labels(args.data)
        todo = {k: list(v) for k, v in labels.items()}
    else:
        todo = imc2023.listing(args.data / "sample_submission.csv")
    if args.scenes:
        todo = {k: v for k, v in todo.items() if f"{k[0]}/{k[1]}" in args.scenes}

    predict = build_predict(args.weights)
    predictions, rows = {}, []
    for (dataset, scene), images in todo.items():
        t0 = time.time()
        frames = load_images([args.data / args.split / im for im in images])
        if args.method == "anchors":
            out = reconstruct(predict, lambda idx: frames[idx], len(images), args.chunk, args.anchors)
        else:
            order = similarity_order(predict.describe(frames))
            out = reconstruct_windows(predict, lambda idx: frames[idx], order, args.chunk, args.overlap)
        E = out["extrinsics"]
        predictions[(dataset, scene)] = {im: (E[k, :, :3], E[k, :, 3]) for k, im in enumerate(images)}
        row = {"dataset": dataset, "scene": scene, "images": len(images), "chunks": len(out["chunks"]),
               "seconds": round(time.time() - t0, 1), "peak_gib": round(max(predict.peak), 2), "alignment": out["alignment"]}  # fmt: skip
        if args.split == "train":
            from ra.eval.imc_maa import ROTATION_THRESHOLDS, TRANSLATION_THRESHOLDS, score_scene

            key = (dataset, scene)
            row.update(score_scene(labels[key], predictions[key], ROTATION_THRESHOLDS[key], TRANSLATION_THRESHOLDS[key]))
        rows.append(row)
        print(
            f"{dataset}/{scene}: {len(images)} images, {row['chunks']} chunks, {row['seconds']}s, {row['peak_gib']} GiB"
            + (f", mAA={row['maa']:.3f} (rot {row['maa_rot']:.3f}, trans {row['maa_trans']:.3f})" if "maa" in row else ""),
            flush=True,
        )

    if args.submission:
        imc2023.write_submission(args.submission, predictions)
        print("submission ->", args.submission)
    if args.split == "train":
        from ra.eval.imc_maa import summarise

        summary = summarise({(r["dataset"], r["scene"]): r for r in rows})
        print(f"mAA={summary['maa']:.4f}", " ".join(f"{d}={v:.3f}" for d, v in summary["per_dataset"].items()))
        out = paths.RUNS / "imc2023" / (f"train_{args.method}_chunk{args.chunk}_" + (f"anchors{args.anchors}" if args.method == "anchors" else f"overlap{args.overlap}") + ".json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({**vars(args), "data": str(args.data), "weights": str(args.weights), "submission": str(args.submission), "summary": summary, "scenes": rows}))
        print("->", out)


if __name__ == "__main__":
    main()
