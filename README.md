# reconstruct_anything

From-scratch reimplementation of the inference path of **VGGT** (Visual Geometry Grounded Transformer,
CVPR 2025), validated against the released weights, with three evaluations:

1. A subset of the paper's tables (camera pose on CO3Dv2, point maps on ETH3D).
2. Kaggle Image Matching Challenge 2023.
3. Real captures from a ROS 2 robot (Jetson Orin Nano + RealSense D435).

## Model in one paragraph

Input: 1 to ~20 RGB images of one scene, no calibration. Output per image: a camera (position, rotation,
field of view, relative to the first image), a depth map with confidence, and a per-pixel 3D point map
with confidence. Distances are in a normalised unit, not metres.

## Milestones

| | Milestone | Status |
|---|---|---|
| M0 | Repo, workstation environment, official reference | done |
| M1 | Pin target tables and numbers in `docs/targets.md` | done |
| M2 | Dump oracle activations from the official model | done |
| M3 | Reimplement model, parity test per module | done |
| M4 | Reimplement metrics, validate on official outputs | done |
| M5 | Reproduce paper tables | Done: CO3Dv2 reproduced, ETH3D not reproduced (see `docs/results.md`) |
| M6 | Kaggle IMC 2023 (local mAA, then late submission) | Local mAA 0.53 on train (see `docs/results.md`); submission pending |
| M7 | Robot captures vs RealSense depth | Metric scale head trained; robot run scale error 9-26 % zero-shot, 2-3 % after adapting (docs/results.md) |
| M8 | Write-up | |

## Machines

- **Laptop**: edit code here. No GPU.
- **Workstation** (`andre@workstation`, RTX 4070 Laptop 8 GB): runs everything.
  - `~/reconstruct_anything` checkout, updated by `git push ws main`
  - `~/ra_data/{weights,oracle,datasets,runs}` heavy artefacts (override with `RA_DATA`)
  - `~/ra_ref/vggt` official code, used only as a reference oracle; `src/ra` never imports it
  - conda env `ra`

```bash
git push ws main
```

```bash
ssh andre@workstation 'cd ~/reconstruct_anything && ~/miniconda3/envs/ra/bin/python -m pytest -q'
```

## Running the official model in 8 GB

Full-precision weights (about 5 GB) leave no room for activations on the 8 GB card. Storing the trunk
(aggregator) weights in bfloat16 fixes it; the trunk already computes in bfloat16 under autocast.

```bash
python scripts/run_model.py --impl official ~/ra_ref/vggt/examples/kitchen/images --frames 16 --half-trunk
```

| Frames (350x518) | Forward | Peak GPU |
|---|---|---|
| 8 | 1.6 s | 4.5 GiB |
| 16 | 3.3 s | 4.8 GiB |
| 25 | 5.5 s | 5.1 GiB |

For strict parity tests, dump the oracle on CPU in float32 instead (the workstation has 46 GB RAM).

## Parity with the official model

`scripts/dump_oracle.py` runs the official code in float32 on CPU for four inputs (4 frames at 350x518,
3 frames at 392x518, 2 frames at 518x518, 1 frame) and saves its activations. `tests/test_parity.py`
loads the released weights into our model (strict load) and compares the patch encoder, the four tapped
trunk layers, each head in isolation, the end-to-end outputs, image loading, pose decoding and
unprojection. In float32 on CPU our outputs are bit-identical to the official ones on all four inputs.

On the GPU with bfloat16 trunk weights the two implementations differ by half-precision rounding
(relative difference about 1e-3 in pose, 3e-3 to 6e-3 in depth and points):

| Frames (350x518) | Ours | Official |
|---|---|---|
| 8 | 1.5 s, 4.8 GiB | 1.6 s, 4.5 GiB |
| 25 | 5.3 s, 5.4 GiB | 5.5 s, 5.1 GiB |

```bash
python scripts/dump_oracle.py
python -m pytest tests/test_parity.py     # about 4 minutes on CPU
python scripts/run_model.py ~/ra_ref/vggt/examples/kitchen/images --frames 16 --half-trunk
```

Two things the code does that the paper does not describe: the camera head is run four times, each
pass conditioned on the previous estimate; and the residual units in the dense head add `relu(x)`
rather than `x` on the skip path.

## Licence note

The released VGGT weights are under a non-commercial licence. This project uses them for coursework only.
