# Results

Hardware: RTX 4070 Laptop (8 GB). Trunk weights stored in bfloat16 and run under bfloat16 autocast; heads
in float32. Targets and protocols are in `targets.md`.

## T1. Camera pose on CO3Dv2

Protocol: the reference repository's quick evaluation. 41 categories, `fewview_dev` test split, at most 10
sequences per category (399 scenes), 10 random frames per scene, AUC over all frame pairs pooled per
category, then averaged over categories. Our frame selection reproduces the reference script's random
draws for a given seed. Run with `scripts/eval_co3d.py`.

| Model | Seed | AUC@30 | AUC@15 | AUC@5 | AUC@3 |
|---|---|---|---|---|---|
| Ours | 0 | 89.73 | 83.80 | 67.97 | 57.42 |
| Official model, our pipeline | 0 | 89.71 | 83.76 | 67.94 | 57.41 |
| Official README (their run) | 0 | 89.98 | 83.89 | 67.45 | 56.65 |
| Ours | 1 | 89.54 | 83.07 | 66.07 | 54.97 |
| Ours | 2 | 90.67 | 84.73 | 68.48 | 57.44 |
| Ours | 3 | 89.59 | 83.46 | 66.91 | 56.03 |
| Ours | 4 | 89.72 | 83.67 | 67.18 | 56.27 |
| **Ours, mean of seeds 0-4** | | **89.85** | 83.75 | 67.32 | 56.43 |
| Paper, Table 1 (feed-forward) | | 88.2 | | | |

Reading:

- **Ours vs official model (same pipeline, seed 0): 89.73 vs 89.71.** The 0.02 gap is half-precision
  rounding; in float32 the two are bit-identical (see the parity tests).
- **Ours vs the official README, seed 0: 89.73 vs 89.98.** Same frames, same metric (our metric code is
  tested against theirs). Differences that remain: they keep float32 weights and use a checkpoint with a
  re-tuned tracking head; we store trunk weights in bfloat16 to fit 8 GB.
- **Seed-to-seed spread: standard deviation 0.4 points** (range 89.54-90.67), larger than either gap above.
- **Ours vs paper: 89.85 vs 88.2.** We are 1.6 points above the paper. The reference repository says the
  same of its own code (89.5 on the full test set, "slightly higher than the 88.2 reported in the paper
  due to implementation differences"), so the released model and evaluation do not reproduce the paper's
  number exactly; they exceed it.
- Caveat: this is the quick protocol (at most 10 sequences per category), not the full test set.

## T2. Point maps on ETH3D

**Not reproduced: our errors are about half the paper's, and the protocols are probably not the same.**

Protocol (ours; the paper does not state resolution, units or scene list): 13 training scenes, 10 random
frames per scene, 518 px wide input, pixels with ground truth only, Umeyama similarity alignment on
per-pixel correspondences, then accuracy (prediction to ground truth) and completeness (ground truth to
prediction) as mean nearest-neighbour distance in metres. Mean over scenes, then mean and standard
deviation over 5 seeds. Run with `scripts/eval_eth3d.py`.

| Model | Variant | Acc. | Comp. | Overall |
|---|---|---|---|---|
| Ours, 5 seeds | Point head | 0.356 +- 0.035 | 0.389 +- 0.068 | 0.373 +- 0.049 |
| Ours, 5 seeds | Depth + camera | 0.372 +- 0.058 | 0.358 +- 0.081 | 0.365 +- 0.069 |
| Ours, seed 0 | Point head | 0.358 | 0.381 | 0.370 |
| Official model, our pipeline, seed 0 | Point head | 0.358 | 0.381 | 0.370 |
| Ours, seed 0 | Depth + camera | 0.444 | 0.431 | 0.437 |
| Official model, our pipeline, seed 0 | Depth + camera | 0.443 | 0.430 | 0.436 |
| Paper, Table 3 | Point head | 0.901 | 0.518 | 0.709 |
| Paper, Table 3 | Depth + camera | 0.873 | 0.482 | 0.677 |

Reading:

- **Ours vs official model: identical to three decimals** on the scene mean (seed 0). The reimplementation
  is not the source of any gap.
- **Ours vs paper: 0.373 vs 0.709 overall.** We cannot say which protocol difference explains this. The
  paper's accuracy is much worse than its completeness (0.90 vs 0.52); ours are about equal. That pattern
  suggests the paper scores all predicted pixels, or uses a different ground-truth cloud, where we score
  only pixels that have ground truth. This is a guess and is not tested.
- **The paper's claim that depth + camera beats the point head is not confirmed.** Overall 0.365 vs 0.373,
  a difference far inside the seed spread (0.05-0.07); depth + camera wins in 31 of 65 scene draws.
- **The mean is dominated by a few large outdoor scenes.** Per-scene overall error (point head, mean of 5
  seeds) ranges from 0.03 m (office, kicker) to 1.1 m (delivery_area) and 1.4 m (meadow). The median over
  all 65 scene draws is 0.136 m (point head) and 0.149 m (depth + camera).
- Single draws can fail badly: delivery_area seed 1 scores 3.2 m against 0.4-0.9 m on the other seeds.

Data preparation (`scripts/prepare_eth3d.py`): ETH3D's ground-truth depth is given for the original,
lens-distorted photos. We undistort each photo to a pinhole camera and resample its depth with the same
mapping, giving a ground-truth 3D point for 39-85% of pixels depending on the scene. Check: points from
one image projected into the next agree with that image's own ground-truth depth to a median of
0.02-0.13% in every scene.

## M6. Kaggle Image Matching Challenge 2023 (beyond the paper)

The task is to estimate a camera pose for every image of a scene (15-911 images). The score is the mean
average accuracy (mAA) of relative poses over all image pairs: a pair counts at threshold k if its
rotation error is under the k-th of 10 rotation thresholds and its translation error under the k-th of 10
distance thresholds (metres, per scene). Our metric is a vectorised copy of the organisers' notebook and
agrees with it exactly (`tests/test_imc.py`). Local scores use the 7 train scenes the organisers' notebook
gives thresholds for; the 16 phototourism train scenes have none and are not scored. Run with
`scripts/eval_imc.py`. The model alone is used: no feature matching, no bundle adjustment.

Scenes larger than 24 images (the most that fits in 8 GB at 518 x 518) are split into chunks and stitched
with a similarity transform fitted on predicted 3D points of frames that two chunks share. Two ways of
choosing chunks were compared (`src/ra/chunking.py`):

- **anchors**: 6 frames, spread over the scene, are in every chunk; every chunk is aligned to the first.
- **windows**: images are ordered by visual similarity (the model's own image encoder, mean-pooled), and
  cut into windows of 24 that overlap by 8; each window is aligned to the frames already placed.

| Scene | Images | Chunks | mAA, anchors | mAA, windows |
|---|---|---|---|---|
| haiper/bike | 15 | 1 | 0.872 | 0.861 |
| haiper/chairs | 16 | 1 | 0.788 | 0.700 |
| haiper/fountain | 23 | 1 | 0.914 | 0.895 |
| heritage/cyprus | 30 | 2 | 0.270 | 0.192 |
| heritage/dioscuri | 174 | 10-11 | 0.010 | 0.020 |
| heritage/wall | 43 | 3 | 0.092 | 0.150 |
| urban/kyiv-puppet-theater | 26 | 2 | 0.545 | 0.652 |
| **Score** (mean of dataset means) | | | **0.509** | **0.530** |

Reading:

- **Where one forward pass sees the whole scene, the model is good**: 0.70-0.91 on the haiper scenes.
- **The two chunking methods are not distinguishable.** Their gap (0.02) is smaller than the effect of
  image order alone: the single-chunk haiper scenes change by up to 0.09 between the two columns only
  because the windows method feeds the same images in a different order (the first image fixes the world
  frame).
- **The heritage scenes fail because of the model, not the chunking.** Scoring each 24-image window on
  its own, before any stitching: dioscuri 0.10, wall 0.22, cyprus 0.29 (mean over windows). With windows
  built from the true camera positions instead of image similarity: 0.14, 0.22, 0.31. So even perfectly
  chosen groups of 24 images are poorly reconstructed, and stitching then loses more on the largest scene
  (dioscuri: 0.10 per window, 0.02 overall). These scenes have wide baselines and tight thresholds (wall:
  0.2 degrees at the strictest).
- For reference, the leading competition entries used feature matching plus COLMAP; this is a
  feed-forward baseline, not an attempt to compete with them.

Late submission: `kaggle/imc2023_submission.ipynb` (not yet submitted).

## Metric scale head (our addition, trained)

VGGT's depth is in a per-scene normalised unit. We train a small head on the frozen model that predicts
one number per group of frames: metres per model unit. Nothing in the released model does this.

- Head: `src/ra/model/scale_head.py` (about 2 M parameters), reading each frame's camera token (and
  optionally the mean patch token) from the last trunk layer. Trunk and released heads are frozen.
- Target: log median(sensor depth / model depth) over trusted pixels (`src/ra/scale.py`).
- Training data: 12 TUM RGB-D sequences (Kinect), 150 groups of 8-24 frames each = 1,800 groups.
  Validation: 2 sequences. Test: 4 TUM sequences of scenes not in training (600 groups).
- Robot test: one 225 s SortBots run in room SEH 6040 (RealSense D435, 2,571 colour/depth pairs,
  extracted with `scripts/extract_bag.py`), split in time into a first and a second half, 300 groups each.
- Run on a Jetson AGX Thor, bfloat16 autocast: `scripts/cache_scale_tokens.py`, then
  `scripts/train_scale_head.py --adapt seh6040_a`. ScaleHead rows are the mean of 3 seeds.

Median relative scale error (lower is better) / share of groups within 25 %:

| Method | TUM test (unseen scenes) | Robot, 1st half | Robot, 2nd half |
|---|---|---|---|
| Constant (training median) | 55.3 % / 25 % | 43.0 % / 4 % | 44.7 % / 4 % |
| Ridge regression on mean camera token | 13.9 % / 73 % | 10.6 % / 90 % | 66.5 % / 33 % |
| ScaleHead, camera tokens | 23.0 % / 53 % | 9.3 % / 93 % | 25.7 % / 76 % |
| ScaleHead, camera + patch tokens | 22.7 % / 53 % | 10.8 % / 95 % | 21.0 % / 76 % |
| Constant fitted on robot 1st half | | (fitted) | 3.7 % / 94 % |
| ScaleHead (camera), adapted on robot 1st half | | (trained) | 2.3 % / 100 % |
| ScaleHead (camera + patch), adapted on robot 1st half | | (trained) | 2.7 % / 100 % |

Depth in metres with no alignment to ground truth (AbsRel, lower is better; oracle = the true scale):

| Method | TUM test | Robot, 2nd half |
|---|---|---|
| Constant (training median) | 0.480 | 0.427 |
| ScaleHead, camera + patch tokens | 0.257 | 0.181 |
| ScaleHead (camera), adapted on robot 1st half | | 0.050 |
| Oracle scale | 0.047 | 0.040 |

What this shows:

- The frozen tokens do carry absolute scale. With no robot data, the head cuts the scale error on the
  robot run from about 44 % to 9-26 %, and on unseen TUM scenes from 55 % to 23 %.
- With the true scale, VGGT's depth is within 4-5 % of the sensor (oracle rows), so scale is most of
  the remaining error.
- Zero-shot accuracy is not yet good enough for driving: about a quarter of groups are off by more
  than 25 %. The linear probe is better than the head on TUM test but collapses on the robot's second
  half, so it is not reliable either.
- After adapting on the first half of the run, the second half is within 2-3 %, and depth error (0.050)
  is close to the oracle (0.040). A constant fitted on the same half already reaches 3.7 %, so most of
  that gain is "same room, similar scale"; the head's edge over it is small (worst cases: 100 % vs 94 %
  within 25 %).

Limits: one robot run in one room; both halves show the same room, so the adapted rows are few-shot
and not a test of new places. TUM has about ten distinct rooms, all indoor. ETH3D (laser ground truth,
some outdoor) is not evaluated yet. The adapted heads' TUM numbers are left out: they come from a
single seed after robot fine-tuning and are not comparable to the rows above.

### Scale head on ETH3D (zero-shot, laser ground truth)

`scripts/eval_scale_eth3d.py`: 13 scenes, 4 random groups of up to 16 photos each (52 groups; `meadow` and
`pipes` have 16 or fewer photos, so their 4 groups are identical). Nothing from ETH3D was used in training.
Indoor/outdoor labels are ours.

| Method | All: scale err / within 25% / AbsRel | Indoor (7 scenes) | Outdoor (6 scenes) |
|---|---|---|---|
| Constant (TUM training median, 2.01) | 63.9% / 6% / 0.620 | 40.2% / 11% / 0.483 | 79.0% / 0% / 0.779 |
| ScaleHead, camera tokens | 44.4% / 8% / 0.457 | 47.0% / 4% / 0.481 | 42.2% / 12% / 0.428 |
| ScaleHead, camera + patch tokens | 36.1% / 19% / 0.387 | 33.0% / 29% / 0.305 | 44.6% / 8% / 0.484 |
| Oracle scale | 0 / 100% / 0.034 | 0.032 | 0.036 |

The head moves in the right direction (it predicts 2.2 to 7.3 m per unit where the truth is 2.5 to 21) but
compresses the range: it overestimates small rooms (office: 3.3 vs 2.6) and underestimates large scenes
(facade: 4.9 vs 19.7). Not accurate enough to use outside rooms like the training set.
