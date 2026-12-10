"""Kaggle Image Matching Challenge 2023 data.

Download (needs the competition rules accepted on your Kaggle account):

    kaggle competitions download -c image-matching-challenge-2023 -p ~/ra_data/datasets/imc2023
    cd ~/ra_data/datasets/imc2023 && unzip image-matching-challenge-2023.zip

Poses are world-to-camera (x_cam = R @ x_world + t), as COLMAP writes them; ground-truth translations
in train_labels.csv are in metres. Image keys are paths relative to the split folder, e.g.
"haiper/bike/images/image_004.jpeg", which is the `image_path` column of a submission.
"""

from pathlib import Path

import numpy as np

from ra import paths

ROOT = paths.DATASETS / "imc2023"


def _parse(R: str, t: str):
    return np.array([float(x) for x in R.split(";")]).reshape(3, 3), np.array([float(x) for x in t.split(";")])


def train_labels(root: Path = ROOT) -> dict:
    """(dataset, scene) -> {image_path: (R, t)} in file order."""
    out = {}
    lines = (root / "train" / "train_labels.csv").read_text().strip().splitlines()
    header = lines[0].split(",")
    col = {name: header.index(name) for name in header}
    image_col = "image_path" if "image_path" in col else "image_name"
    for line in lines[1:]:
        f = line.split(",")
        dataset, scene, image = f[col["dataset"]], f[col["scene"]], f[col[image_col]]
        if not image.startswith(f"{dataset}/{scene}/"):
            image = f"{dataset}/{scene}/images/{image}"
        out.setdefault((dataset, scene), {})[image] = _parse(f[col["rotation_matrix"]], f[col["translation_vector"]])
    return out


def listing(csv: Path) -> dict:
    """Image list from a submission-format CSV (e.g. sample_submission.csv): (dataset, scene) -> [image_path]."""
    out = {}
    lines = Path(csv).read_text().strip().splitlines()
    header = lines[0].split(",")
    col = {name: header.index(name) for name in header}
    for line in lines[1:]:
        f = line.split(",")
        out.setdefault((f[col["dataset"]], f[col["scene"]]), []).append(f[col["image_path"]])
    return out


def write_submission(path: Path, predictions: dict) -> None:
    """predictions: (dataset, scene) -> {image_path: (R, t)}."""

    def fmt(a):
        return ";".join(f"{x:.9g}" for x in np.asarray(a).reshape(-1))

    rows = ["image_path,dataset,scene,rotation_matrix,translation_vector"]
    for (dataset, scene), images in predictions.items():
        rows += [f"{im},{dataset},{scene},{fmt(R)},{fmt(t)}" for im, (R, t) in images.items()]
    Path(path).write_text("\n".join(rows) + "\n")
