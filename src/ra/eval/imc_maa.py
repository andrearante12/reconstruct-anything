"""Image Matching Challenge 2023 metric: mean average accuracy (mAA) of relative poses.

A vectorised copy of the organisers' notebook `eduardtrulls/imc2023-evaluation` (tested against it in
tests/test_imc.py). For every image pair in a scene, the relative pose is taken from the ground truth and
from the prediction. Rotation error is the angle between the two relative rotations. Translation error is
in metres: the predicted relative translation is rescaled to the ground-truth length and the distance
taken, up to sign. A pair is correct at threshold k if both errors are within the k-th rotation and
translation thresholds; mAA is the fraction correct averaged over the 10 thresholds. Scenes are averaged
within a dataset, then datasets are averaged.
"""

import numpy as np

# Thresholds for the train split, from the organisers' notebook (degrees, metres).
ROTATION_THRESHOLDS = {
    **{("haiper", s): np.linspace(1, 10, 10) for s in ["bike", "chairs", "fountain"]},
    **{("heritage", s): np.linspace(1, 10, 10) for s in ["cyprus", "dioscuri"]},
    ("heritage", "wall"): np.linspace(0.2, 10, 10),
    ("urban", "kyiv-puppet-theater"): np.linspace(1, 10, 10),
}
TRANSLATION_THRESHOLDS = {
    **{("haiper", s): np.geomspace(0.05, 0.5, 10) for s in ["bike", "chairs", "fountain"]},
    **{("heritage", s): np.geomspace(0.1, 2, 10) for s in ["cyprus", "dioscuri"]},
    ("heritage", "wall"): np.geomspace(0.05, 1, 10),
    ("urban", "kyiv-puppet-theater"): np.geomspace(0.5, 5, 10),
}


def quaternion_from_matrix(R: np.ndarray) -> np.ndarray:
    """(..., 3, 3) -> (..., 4) unit quaternions (w, x, y, z), w >= 0; same construction as the notebook."""
    R = np.asarray(R, dtype=np.float64)
    m = {f"{i}{j}": R[..., i, j] for i in range(3) for j in range(3)}
    z = np.zeros_like(m["00"])
    K = np.stack(
        [
            np.stack([m["00"] - m["11"] - m["22"], z, z, z], -1),
            np.stack([m["01"] + m["10"], m["11"] - m["00"] - m["22"], z, z], -1),
            np.stack([m["02"] + m["20"], m["12"] + m["21"], m["22"] - m["00"] - m["11"], z], -1),
            np.stack([m["21"] - m["12"], m["02"] - m["20"], m["10"] - m["01"], m["00"] + m["11"] + m["22"]], -1),
        ],
        -2,
    ) / 3.0
    w, V = np.linalg.eigh(K)  # reads the lower triangle, as the notebook's K is lower-triangular
    q = np.take_along_axis(V, np.argmax(w, -1)[..., None, None], -1)[..., 0][..., [3, 0, 1, 2]]
    return np.where(q[..., :1] < 0, -q, q)


def pair_errors(R_gt, t_gt, R_pred, t_pred, eps: float = 1e-15):
    """Absolute world-to-camera poses for one scene, (N, 3, 3) and (N, 3) each -> (rot_deg, trans_m) per pair i < j."""
    i, j = np.triu_indices(len(R_gt), k=1)

    def relative(R, t):
        dR = R[j] @ np.swapaxes(R[i], -1, -2)
        dT = t[j] - (dR @ t[i][..., None])[..., 0]
        return dR, dT

    dR_gt, dT_gt = relative(np.asarray(R_gt, np.float64), np.asarray(t_gt, np.float64))
    dR, dT = relative(np.asarray(R_pred, np.float64), np.asarray(t_pred, np.float64))

    q_gt, q = quaternion_from_matrix(dR_gt), quaternion_from_matrix(dR)
    q = q / (np.linalg.norm(q, axis=-1, keepdims=True) + eps)
    q_gt = q_gt / (np.linalg.norm(q_gt, axis=-1, keepdims=True) + eps)
    loss_q = np.maximum(eps, 1.0 - np.sum(q * q_gt, -1) ** 2)
    err_q = np.degrees(np.arccos(1 - 2 * loss_q))

    scale = np.linalg.norm(dT_gt, axis=-1, keepdims=True)
    dT = scale * dT / (np.linalg.norm(dT, axis=-1, keepdims=True) + eps)
    err_t = np.minimum(np.linalg.norm(dT_gt - dT, axis=-1), np.linalg.norm(dT_gt + dT, axis=-1))
    return err_q, err_t


def maa(err_q, err_t, ths_q, ths_t) -> dict:
    acc = [np.mean((err_q <= a) & (err_t <= b)) for a, b in zip(ths_q, ths_t)]
    acc_q = [np.mean(err_q <= a) for a in ths_q]
    acc_t = [np.mean(err_t <= b) for b in ths_t]
    return {"maa": float(np.mean(acc)), "maa_rot": float(np.mean(acc_q)), "maa_trans": float(np.mean(acc_t))}


def score_scene(gt: dict, pred: dict, ths_q, ths_t) -> dict:
    """gt, pred: image -> (R (3, 3), t (3,)). Every ground-truth image must be predicted."""
    images = list(gt)
    missing = [im for im in images if im not in pred]
    assert not missing, f"{len(missing)} images not predicted, e.g. {missing[:3]}"
    err_q, err_t = pair_errors(
        np.stack([gt[im][0] for im in images]), np.stack([gt[im][1] for im in images]),
        np.stack([pred[im][0] for im in images]), np.stack([pred[im][1] for im in images]),
    )  # fmt: skip
    return {**maa(err_q, err_t, ths_q, ths_t), "images": len(images), "pairs": len(err_q)}


def summarise(per_scene: dict) -> dict:
    """per_scene: (dataset, scene) -> score_scene result. Mean over scenes per dataset, then over datasets."""
    datasets = sorted({d for d, _ in per_scene})
    per_dataset = {d: float(np.mean([r["maa"] for (dd, _), r in per_scene.items() if dd == d])) for d in datasets}
    return {"maa": float(np.mean(list(per_dataset.values()))), "per_dataset": per_dataset}
