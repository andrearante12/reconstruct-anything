"""Relative camera pose errors and AUC, as used for the CO3Dv2 / RealEstate10K pose tables.

For every pair of frames (i, j) in a scene we compare the predicted relative pose with the ground-truth
relative pose. Each pair gets a rotation error and a translation-direction error, both in degrees; the
pair's error is the larger of the two. AUC@t is the area under the curve "fraction of pairs with error
below x" for x from 0 to t degrees, sampled at whole degrees.

Relative poses are invariant to the choice of world frame, and translation is compared by direction
only, so no alignment or scale fitting between prediction and ground truth is needed.
"""

import numpy as np
import torch


def _split(extrinsics: torch.Tensor):
    E = extrinsics.double()
    return E[..., :3, :3], E[..., :3, 3]


def relative_pose_errors(pred: torch.Tensor, gt: torch.Tensor) -> tuple:
    """pred, gt: world-to-camera extrinsics (N, 3, 4) or (N, 4, 4). Returns (rot_deg, trans_deg) over all pairs i < j."""
    n = pred.shape[0]
    i, j = torch.triu_indices(n, n, offset=1)

    def relative(extrinsics):
        R, t = _split(extrinsics)
        # T_i @ inverse(T_j): maps camera j coordinates to camera i coordinates
        R_rel = R[i] @ R[j].transpose(-1, -2)
        t_rel = t[i] - (R_rel @ t[j][..., None])[..., 0]
        return R_rel, t_rel

    R_p, t_p = relative(pred)
    R_g, t_g = relative(gt)

    # angle of the rotation taking the predicted relative rotation to the true one
    cos = ((R_g.transpose(-1, -2) @ R_p).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    rot = torch.rad2deg(torch.acos(cos.clamp(-1, 1)))

    # angle between translation directions; the sign is treated as ambiguous, so the error is at most 90
    eps = 1e-15
    d_p = t_p / (t_p.norm(dim=-1, keepdim=True) + eps)
    d_g = t_g / (t_g.norm(dim=-1, keepdim=True) + eps)
    trans = torch.rad2deg(torch.acos((d_p * d_g).sum(-1).abs().clamp(max=1)))
    return rot.numpy(), trans.numpy()


def auc(rot_deg: np.ndarray, trans_deg: np.ndarray, threshold: int = 30) -> float:
    """Area under the accuracy curve of max(rotation error, translation error), in [0, 1]."""
    err = np.maximum(rot_deg, trans_deg)
    return float(np.mean([(err < k).mean() for k in range(1, threshold + 1)]))


def summarise(per_category: dict, thresholds=(30, 15, 5, 3)) -> dict:
    """per_category: {name: (rot_deg, trans_deg)} pooled over that category's scenes.

    Returns per-category AUCs and their unweighted mean over categories (the number papers report).
    """
    table = {c: {f"auc@{t}": auc(r, e, t) for t in thresholds} for c, (r, e) in per_category.items()}
    mean = {f"auc@{t}": float(np.mean([row[f"auc@{t}"] for row in table.values()])) for t in thresholds}
    return {"mean": mean, "categories": table}
