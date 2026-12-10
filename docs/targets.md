# Replication targets

Source: VGGT, arXiv 2503.11651v1 (CVPR 2025), read from the arXiv HTML on 2026-12-01. Numbers below are
copied from the paper's tables. "Not stated" means the paper does not say, so we must choose and report it.

## What counts as success

Each target is compared three ways, and all three go in `docs/results.md`:

1. **Ours vs official code**, same images, same precision: should agree to within numerical noise.
   This is the real test of the reimplementation.
2. **Official code on our hardware vs paper**: shows how much of any gap is protocol or checkpoint, not us.
3. **Ours vs paper**: the headline number.

Frames are sampled randomly in the paper with no seed given, so we report mean and spread over 5 seeds.

## T1. Camera pose on CO3Dv2 (primary) — paper Table 1

| Method | Re10K AUC@30 | CO3Dv2 AUC@30 | Time (H100) |
|---|---|---|---|
| DUSt3R | 67.7 | 76.7 | ~7 s |
| MASt3R | 76.4 | 81.8 | ~9 s |
| VGGSfM v2 | 78.9 | 83.4 | ~10 s |
| **VGGT (feed-forward)** | 85.3 | **88.2** | ~0.2 s |
| VGGT (with BA) | 93.5 | 91.8 | ~1.8 s |

- **Target: 88.2 AUC@30 on CO3Dv2, feed-forward.**
- Protocol: 10 randomly selected images per scene, following PoseDiffusion. For every image pair, compute
  relative rotation error and relative translation direction error in degrees; AUC@30 is the area under
  the accuracy curve of the per-pair worse of the two, over thresholds up to 30 degrees.
- Not stated: test split and sequence list, input resolution.
- Caveat: the official repo README reports **89.98** for the released `VGGT-1B` checkpoint on CO3D, so the
  released weights are not the exact model behind the paper's 88.2. Comparison 2 above will show this.
- Caveat: we evaluate a category subset because of disk space; the subset is listed with the result.
- Out of scope: RealEstate10K (data must be scraped from YouTube), the BA variant.

## T2. Point maps on ETH3D (primary) — paper Table 3

| Method | Acc. ↓ | Comp. ↓ | Overall ↓ | Time |
|---|---|---|---|---|
| DUSt3R | 1.167 | 0.842 | 1.005 | ~7 s |
| MASt3R | 0.968 | 0.684 | 0.826 | ~9 s |
| **VGGT (point head)** | **0.901** | **0.518** | **0.709** | ~0.2 s |
| **VGGT (depth + camera)** | **0.873** | **0.482** | **0.677** | ~0.2 s |

- **Targets: both VGGT rows**, including the paper's claim that depth + camera beats the point head.
- Protocol: 10 randomly sampled frames per scene; predicted cloud aligned to ground truth with Umeyama;
  invalid points removed with the official masks. Accuracy is the mean nearest distance from prediction to
  ground truth, completeness the reverse, overall their average.
- Not stated: input resolution, units, which ETH3D scenes, confidence filtering.

## T3. Camera pose on IMC phototourism (stretch) — paper Table 10, appendix C

| Method | Test-time opt. | AUC@3 | AUC@5 | AUC@10 | Runtime |
|---|---|---|---|---|---|
| DUSt3R | yes | 13.46 | 21.24 | 35.62 | ~7 s |
| MASt3R | yes | 30.25 | 46.79 | 57.42 | ~9 s |
| VGGSfM v2 | yes | 59.32 | 67.78 | 76.82 | ~10 s |
| **VGGT (feed-forward)** | no | **39.23** | **52.74** | **71.26** | 0.2 s |
| VGGT + BA | yes | 66.37 | 75.16 | 84.91 | 1.8 s |

- This is the original Image Matching Challenge phototourism benchmark, **not** Kaggle IMC 2023. Different
  scenes and a different metric (AUC here, mAA on Kaggle), so the Kaggle score in M6 is an extension and
  has no paper number to match.
- Useful context for M6: feed-forward VGGT is strong at loose thresholds and weak at tight ones.
- Not stated: frames per scene, resolution.

## T4. Runtime and memory — paper Table 9

Paper, H100, 336x518, backbone only (each DPT head adds about 0.03 s and 0.2 GB per frame):

| Frames | 1 | 2 | 4 | 8 | 10 | 20 | 50 | 100 | 200 |
|---|---|---|---|---|---|---|---|---|---|
| Time (s) | 0.04 | 0.05 | 0.07 | 0.11 | 0.14 | 0.31 | 1.04 | 3.12 | 8.75 |
| Peak mem (GB) | 1.88 | 2.07 | 2.45 | 3.23 | 3.63 | 5.58 | 11.41 | 21.15 | 40.63 |

Ours so far (official code, RTX 4070 Laptop 8 GB, 350x518, bf16 trunk weights, both DPT heads):
8 frames 1.6 s / 4.5 GiB, 16 frames 3.3 s / 4.8 GiB, 25 frames 5.5 s / 5.1 GiB.
Not a like-for-like comparison; reported as a hardware note, not a pass/fail target.

## Not targeted

| Paper table | Why not |
|---|---|
| 2: DTU multi-view depth (VGGT 0.389 / 0.374 / 0.382) | Views, resolution and alignment not stated; possible later extra |
| 4: ScanNet-1500 matching | Needs the tracking head, which we do not reimplement |
| 5, 6: ablations | Need retraining |
| 7: novel view synthesis, 8: TAP-Vid tracking | Need fine-tuned models that were not released |

## Architecture facts to implement against (paper section 3, appendix B)

- Patchify with DINOv2 ViT-L, patch size 14. Longer image side 518 px; other side a multiple of 14.
- Per frame: 1 camera token + 4 register tokens prepended; the first frame has its own learnable set.
- Trunk: 24 blocks, each one frame-wise then one global self-attention layer. Width 1024, 16 heads,
  QK-norm, LayerScale. About 1.2 B parameters in total.
- Camera: 9 numbers = translation (3) + rotation quaternion (4) + field of view (2). Principal point at the
  image centre. First camera is the identity.
- Camera head: paper says four self-attention layers then a linear layer. **Check against the official
  code in M3**; the released implementation may differ in detail (for example iterative refinement).
- DPT head reads tokens from trunk blocks 4, 11, 17, 23; outputs depth, point map and confidences.
- Scale: training targets are normalised by mean point distance to the origin in the first camera's frame;
  predictions are not re-normalised at inference.
