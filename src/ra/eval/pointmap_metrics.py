"""Point cloud alignment and accuracy / completeness, as used for the ETH3D point-map table."""

import numpy as np
from scipy.spatial import cKDTree


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True) -> tuple:
    """Least-squares similarity transform between corresponding points (Umeyama, 1991).

    src, dst: (N, 3). Returns (s, R, t) minimising sum |dst - (s * R @ src + t)|^2.
    """
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:  # avoid a reflection
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / xs.var(0).sum() if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def apply_similarity(points: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return s * points @ R.T + t


def accuracy_completeness(pred: np.ndarray, gt: np.ndarray) -> dict:
    """pred, gt: (N, 3) and (M, 3), already in the same frame.

    accuracy: mean distance from each predicted point to its nearest ground-truth point.
    completeness: mean distance from each ground-truth point to its nearest predicted point.
    overall: their average (Chamfer distance).
    """
    acc = cKDTree(gt).query(pred, workers=-1)[0].mean()
    comp = cKDTree(pred).query(gt, workers=-1)[0].mean()
    return {"acc": float(acc), "comp": float(comp), "overall": float((acc + comp) / 2)}


def evaluate_pointmap(pred: np.ndarray, gt: np.ndarray) -> dict:
    """pred, gt: (N, 3) points that correspond row by row (same pixels).

    The prediction is aligned to the ground truth with a similarity transform fitted on those
    correspondences, then scored. Also reports the mean distance between corresponding points.
    """
    s, R, t = umeyama(pred, gt)
    aligned = apply_similarity(np.asarray(pred, np.float64), s, R, t)
    out = accuracy_completeness(aligned, gt)
    out["pointwise"] = float(np.linalg.norm(aligned - gt, axis=1).mean())
    out["scale"] = float(s)
    return out
