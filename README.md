# Reconstruct Anything

**Plain photos in, a 3D map in metres out.** This project adds real-world scale to
[VGGT](https://arxiv.org/abs/2503.11651) (Wang et al., CVPR 2025), which reconstructs a scene in one
forward pass but has no idea how big it is.

![Robot camera feed beside the 3D map reconstructed from it](docs/figures/robot_map.gif)

*Left: a robot's colour camera. Right: the room, reconstructed from 24 of those frames in one pass and
scaled to metres by our estimator, with no depth sensor. The reconstruction was run offline and is
revealed here in step with the video.*

[Slides (PDF)](https://andrearante12.github.io/assets/projects/reconstruct-anything/slides.pdf) ·
[Interactive 3D viewer](https://andrearante12.github.io/assets/projects/reconstruct-anything/viewer.html) (25 MB) ·
[Full results](docs/results.md)

## What we added

VGGT measures everything in its own "scene unit", whose length in metres changes from scene to scene.
Our **scale estimator** is a small transformer (2.2 M parameters) that reads the frozen model's tokens
and predicts one number per group of photos: metres per scene unit. Multiplying depth and camera
positions by it gives a metric reconstruction.

![Scale estimator architecture](docs/figures/scale_estimator.png)

It is trained on indoor Kinect recordings ([TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)).
VGGT itself is not retrained. The diagram shows the version that reads camera tokens only; the default
also reads each photo's mean patch token (N × 4096 input).

The VGGT inference code in `src/ra/model` is our own implementation. It loads the released weights and
matches the official code bit for bit in float32.

## Results

**Metric depth on a real robot run**, compared with its RealSense D435 depth camera. Mean relative depth
error on the second half of the run, with no alignment to the sensor:

| Scale used | Depth error | At 2 m |
|---|---|---|
| One fixed factor (training median) | 43 % | ± 86 cm |
| **Scale estimator**, never saw this robot or room | **18 %** | ± 36 cm |
| **Scale estimator**, fine-tuned on the first half of the run | **5 %** | ± 10 cm |
| Perfect scale (best VGGT can do) | 4 % | ± 8 cm |

**Camera pose on CO3Dv2**, checking that our VGGT implementation is faithful:

| | AUC@30 |
|---|---|
| Ours, mean of 5 seeds | 89.85 |
| Ours / official model, same frames | 89.73 / 89.71 |
| Paper | 88.2 |

This uses the official repository's quick protocol (at most 10 sequences per category), not the full test set.

### Limitations

- **Not ready for driving.** In a new room, about a quarter of photo groups get a scale that is off by
  more than 25 %.
- **Indoor only.** On ETH3D the median scale error is 33 % indoors and 45 % outdoors; large outdoor scenes
  come out much too small.
- **The fine-tuned result is the same room.** It shows quick calibration, not generalisation. A single
  factor fitted on the first half gets almost as close (3.7 % scale error, against 2.3 %).
- **One robot run, one room.**
- **The paper's ETH3D point-map table was not reproduced.** Our errors are about half the paper's,
  probably because the protocols differ. The official model gives the same numbers as ours in our pipeline.

[docs/results.md](docs/results.md) has every table, the protocols, and the Kaggle Image Matching Challenge
2023 experiments.

## Install

Needs Python 3.10+ and an NVIDIA GPU. 8 GB is enough for about 20 photos at a time.

```bash
git clone https://github.com/andrearante12/reconstruct-anything.git
cd reconstruct-anything
pip install -e ".[dev]"
```

Download the released VGGT weights (about 5 GB). Weights, datasets and training runs live in `~/ra_data`;
set `RA_DATA` to use another folder.

```bash
hf download facebook/VGGT-1B model.safetensors --local-dir ~/ra_data/weights/VGGT-1B
```

## Usage

### Train the scale estimator

The trained estimator weights are not included in this repository, so train them once before running
`infer.py`. The first script downloads each TUM sequence, caches VGGT's tokens and deletes the sequence
again. We ran this on a Jetson AGX Thor; it has not been tested on an 8 GB card.

```bash
for split in train val test; do python scripts/cache_scale_tokens.py tum --split $split --bf16; done
python scripts/train_scale_head.py
```

### Reconstruct a folder of photos

```bash
python scripts/infer.py path/to/photos --out runs_local/myscene --frames 16
```

This writes two files to `--out`:

- `points.ply`: coloured point cloud in metres; opens in MeshLab or CloudCompare
- `scene.npz`: metric depth, confidence, camera poses, intrinsics and the predicted scale

### Run VGGT without the estimator

This needs only the VGGT weights, and prints output shapes, time and peak memory:

```bash
python scripts/run_model.py path/to/photos --frames 16 --half-trunk
```

| Photos (350 × 518) | Time, RTX 4070 Laptop | Peak GPU memory |
|---|---|---|
| 8 | 1.5 s | 4.8 GiB |
| 25 | 5.3 s | 5.4 GiB |

### Tests

```bash
python -m pytest
```

The parity tests also need activations from the official code; see `scripts/dump_oracle.py`.

## Repository layout

| Path | Contents |
|---|---|
| `src/ra/model/` | VGGT (patch encoder, alternating attention, camera and depth heads) and `scale_head.py` |
| `src/ra/geometry/`, `src/ra/eval/` | Camera maths, unprojection and metrics |
| `src/ra/data/`, `src/ra/chunking.py` | Dataset loaders; stitching for scenes too large for one pass |
| `scripts/` | Inference, training, evaluation and data preparation |
| `docs/` | [Results](docs/results.md) and the [paper numbers we targeted](docs/targets.md) |

## Credits and licence

Built on [VGGT](https://github.com/facebookresearch/vggt) by Wang et al. (Visual Geometry Group, Oxford,
and Meta AI). The released VGGT-1B weights are under a non-commercial licence; this is a class project and
uses them for coursework only.
