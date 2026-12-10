"""CO3Dv2 for camera pose evaluation, following the protocol of the official VGGT evaluation script.

Protocol (from the reference repository's evaluation branch):
- the 41 "seen" categories, `fewview_dev` test split, sequences with viewpoint quality > 0.5;
- sequences with fewer than 50 test frames are skipped;
- 10 frames drawn at random per sequence;
- "fast" mode keeps at most 10 randomly chosen sequences per category.

The dataset is 5.3 TB, so instead of downloading it we build a manifest of exactly the frames a given
seed selects and fetch only those images out of the remote archives. To make our frame selection
identical to the reference script's for the same seed, `build_manifest` draws its random numbers in the
same order from the same generators.

CO3Dv2 is released under CC BY-NC 4.0.
"""

import gzip
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .. import paths
from .remote_zip import open_remote_zip

ROOT = paths.DATASETS / "co3d"
LINKS_URL = "https://raw.githubusercontent.com/facebookresearch/co3d/main/co3d/links.json"

# fmt: off
CATEGORIES = [
    "apple", "backpack", "banana", "baseballbat", "baseballglove", "bench", "bicycle", "bottle", "bowl",
    "broccoli", "cake", "car", "carrot", "cellphone", "chair", "cup", "donut", "hairdryer", "handbag",
    "hydrant", "keyboard", "laptop", "microwave", "motorcycle", "mouse", "orange", "parkingmeter", "pizza",
    "plant", "stopsign", "teddybear", "toaster", "toilet", "toybus", "toyplane", "toytrain", "toytruck",
    "tv", "umbrella", "vase", "wineglass",
]
# fmt: on

ANNOTATION_FILES = ("frame_annotations.jgz", "sequence_annotations.jgz", "set_lists/set_lists_fewview_dev.json")


def links() -> dict:
    """{category: [archive urls]}; the first archive of each category holds its annotations."""
    cache = ROOT / "links.json"
    if not cache.exists():
        import urllib.request

        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".part")
        tmp.write_bytes(urllib.request.urlopen(LINKS_URL, timeout=60).read())
        tmp.rename(cache)
    return json.loads(cache.read_text())["full"]


def fetch_annotations(category: str) -> None:
    if all((ROOT / category / f).exists() for f in ANNOTATION_FILES):
        return
    archive, _ = open_remote_zip(links()[category][0])
    for f in ANNOTATION_FILES:
        target = ROOT / category / f
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(f"{category}/{f}"))


def pytorch3d_to_opencv(R, T) -> np.ndarray:
    """CO3D stores cameras in the PyTorch3D convention (row vectors, x left, y up).

    Returns a world-to-camera [R | t] (3, 4) in the OpenCV convention (column vectors, x right, y down).
    """
    R = np.array(R, dtype=np.float64)
    T = np.array(T, dtype=np.float64)
    R[:, :2] *= -1  # flip the camera x and y axes
    T[:2] *= -1
    return np.hstack([R.T, T[:, None]])  # transpose: row-vector to column-vector convention


def test_sequences(category: str, min_quality: float = 0.5) -> dict:
    """{sequence name: [{"filepath", "R", "T"}, ...]} for the fewview_dev test split, in set-list order."""
    base = ROOT / category
    frames = json.loads(gzip.open(base / "frame_annotations.jgz").read())
    sequences = json.loads(gzip.open(base / "sequence_annotations.jgz").read())
    test_list = json.loads((base / "set_lists/set_lists_fewview_dev.json").read_text())["test"]

    good = {s["sequence_name"] for s in sequences if s["viewpoint_quality_score"] > min_quality}
    viewpoint = {(f["sequence_name"], f["frame_number"]): f["viewpoint"] for f in frames}
    out = {}
    for name, frame_number, filepath in test_list:
        if name in good:
            vp = viewpoint[(name, frame_number)]
            out.setdefault(name, []).append({"filepath": filepath, "R": vp["R"], "T": vp["T"]})
    return out


def build_manifest(seed: int = 0, fast: bool = True, frames: int = 10, min_images: int = 50, categories=None) -> list:
    """The scenes an evaluation run with this seed uses.

    Returns [{"category", "sequence", "files": [...], "extrinsics": [[3x4], ...]}, ...].
    """
    categories = categories or CATEGORIES
    links()  # download the index once, before the worker threads need it
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch_annotations, categories))

    # Same generators, seeded and consumed in the same order as the reference script.
    random.seed(seed)
    np.random.seed(seed)
    manifest = []
    for category in categories:
        annotation = test_sequences(category)
        names = sorted(annotation)
        if fast and len(names) >= 10:
            names = sorted(random.sample(names, 10))
        for name in names:
            data = annotation[name]
            if len(data) < min_images or any(sum(d["T"]) > 1e5 for d in data):
                continue
            ids = np.random.choice(len(data), frames, replace=False)
            manifest.append(
                {
                    "category": category,
                    "sequence": name,
                    "files": [data[i]["filepath"] for i in ids],
                    "extrinsics": [pytorch3d_to_opencv(data[i]["R"], data[i]["T"]).tolist() for i in ids],
                }
            )
    return manifest


def manifest_path(seed: int, fast: bool) -> Path:
    return ROOT / "manifests" / f"seed{seed}_{'fast' if fast else 'full'}.json"


def load_manifest(seed: int = 0, fast: bool = True) -> list:
    path = manifest_path(seed, fast)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(build_manifest(seed, fast)))
    return json.loads(path.read_text())


def fetch_images(manifest: list, workers: int = 12) -> dict:
    """Download the manifest's images that are not on disk yet. Returns transfer statistics."""
    wanted = {}
    for scene in manifest:
        for f in scene["files"]:
            if not (ROOT / f).exists():
                wanted.setdefault(scene["category"], set()).add(f)
    jobs = [(url, files) for category, files in wanted.items() for url in links()[category][1:]]

    def fetch_from(job):
        url, files = job
        archive, raw = open_remote_zip(url)
        present = files & set(archive.namelist())
        for f in present:
            target = ROOT / f
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".part")
            tmp.write_bytes(archive.read(f))
            tmp.rename(target)
        return len(present), raw.bytes_fetched

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(fetch_from, jobs))
    missing = [f for files in wanted.values() for f in files if not (ROOT / f).exists()]
    return {
        "archives_opened": len(jobs),
        "images_fetched": sum(r[0] for r in results),
        "megabytes_transferred": round(sum(r[1] for r in results) / 1e6),
        "missing": missing,
    }
