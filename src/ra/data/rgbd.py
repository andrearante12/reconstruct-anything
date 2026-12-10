"""RGB-D sequences with metric depth: TUM RGB-D (Kinect) and folders extracted from the robot's rosbag.

A sequence is a list of colour files and depth files (16-bit PNG, registered to the colour image) plus
the depth unit. TUM sequences are downloaded, used and deleted one at a time (disk is tight).
"""

import json
import shutil
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .. import paths

TUM_URL = "https://cvg.cit.tum.de/rgbd/dataset/{group}/rgbd_dataset_{name}.tgz"
TUM_ROOT = paths.DATASETS / "tum_rgbd"

# Split by sequence. Test sequences are scenes no training sequence shows (the robot hall, the large
# cabinet, the teddy bear); validation sequences revisit training rooms and only pick the epoch.
TUM_SPLITS = {
    "train": ["freiburg1_desk", "freiburg1_room", "freiburg1_360", "freiburg1_floor", "freiburg1_plant",
              "freiburg2_desk", "freiburg2_large_no_loop", "freiburg2_360_hemisphere",
              "freiburg3_long_office_household", "freiburg3_structure_texture_far",
              "freiburg3_nostructure_texture_near_withloop", "freiburg3_sitting_halfsphere"],
    "val": ["freiburg1_desk2", "freiburg3_cabinet"],
    "test": ["freiburg2_pioneer_360", "freiburg2_pioneer_slam", "freiburg3_large_cabinet", "freiburg1_teddy"],
}  # fmt: skip


@dataclass
class Sequence:
    name: str
    rgb: list  # files
    depth: list  # files, same length
    stamps: np.ndarray  # seconds, (N,)
    depth_unit: float  # metres per integer step
    near: float  # the sensor's trusted range, metres
    far: float
    root: Path = None

    def __len__(self):
        return len(self.rgb)


def associate(rgb_stamps, depth_stamps, tolerance: float = 0.02) -> list:
    """Pairs (i, j) of colour and depth indices nearest in time, each used at most once."""
    rgb_stamps, depth_stamps = np.asarray(rgb_stamps), np.asarray(depth_stamps)
    pairs, used = [], set()
    for i, t in enumerate(rgb_stamps):
        j = int(np.abs(depth_stamps - t).argmin())
        if abs(depth_stamps[j] - t) <= tolerance and j not in used:
            used.add(j)
            pairs.append((i, j))
    return pairs


def _read_list(path: Path) -> list:
    rows = [line.split() for line in path.read_text().splitlines() if line and not line.startswith("#")]
    return [(float(t), f) for t, f in rows]


def tum_sequence(name: str) -> Sequence:
    """Download (if needed) and index one TUM RGB-D sequence, e.g. 'freiburg1_desk'."""
    root = TUM_ROOT / f"rgbd_dataset_{name}"
    if not (root / "rgb.txt").exists():
        TUM_ROOT.mkdir(parents=True, exist_ok=True)
        archive = TUM_ROOT / f"{name}.tgz"
        urllib.request.urlretrieve(TUM_URL.format(group=name.split("_")[0], name=name), archive)
        with tarfile.open(archive) as tar:
            tar.extractall(TUM_ROOT, filter="data")
        archive.unlink()
    rgb, depth = _read_list(root / "rgb.txt"), _read_list(root / "depth.txt")
    pairs = associate([t for t, _ in rgb], [t for t, _ in depth])
    return Sequence(name, [root / rgb[i][1] for i, _ in pairs], [root / depth[j][1] for _, j in pairs],
                    np.array([rgb[i][0] for i, _ in pairs]), 1 / 5000, 0.5, 5.0, root)  # fmt: skip


def delete_sequence(seq: Sequence):
    if seq.root is not None and TUM_ROOT in seq.root.parents:
        shutil.rmtree(seq.root)


def bag_sequence(folder, name: str = None) -> Sequence:
    """A folder written by scripts/extract_bag.py (RealSense D435, depth aligned to colour)."""
    folder = Path(folder)
    meta = json.loads((folder / "frames.json").read_text())
    n = len(meta["frames"])
    return Sequence(name or folder.name, [folder / "rgb" / f"{i:06d}.jpg" for i in range(n)],
                    [folder / "depth" / f"{i:06d}.png" for i in range(n)],
                    np.array([f["depth_stamp"] for f in meta["frames"]]), meta["depth_unit_m"], 0.3, 4.0)  # fmt: skip


def load_depth(files, unit: float, hw: tuple) -> torch.Tensor:
    """(S, H, W) metres at the model's input size (nearest neighbour, so no depths are invented)."""
    out = []
    for f in files:
        img = Image.open(f).resize((hw[1], hw[0]), Image.Resampling.NEAREST)
        out.append(torch.from_numpy(np.asarray(img).astype(np.float32) * unit))
    return torch.stack(out)


def sample_groups(stamps: np.ndarray, n_groups: int, rng: np.random.Generator, sizes=(8, 24), spacing=(0.1, 1.0)) -> list:
    """Random groups of frame indices: 8-24 frames, 0.1-1 s apart (log-uniform), anywhere in the sequence."""
    fps = (len(stamps) - 1) / (stamps[-1] - stamps[0])
    groups = []
    while len(groups) < n_groups:
        size = int(rng.integers(sizes[0], sizes[1] + 1))
        step = max(1, round(float(np.exp(rng.uniform(*np.log(spacing)))) * fps))
        span = (size - 1) * step
        if span >= len(stamps):
            continue
        start = int(rng.integers(0, len(stamps) - span))
        groups.append(list(range(start, start + span + 1, step)))
    return groups
