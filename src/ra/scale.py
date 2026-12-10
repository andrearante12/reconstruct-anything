"""Targets and metrics for metric scale: how many metres one unit of the model's depth is."""

import numpy as np
import torch


def scale_target(pred: torch.Tensor, conf: torch.Tensor, gt: torch.Tensor, near: float, far: float,
                 samples: int = 4000, generator: torch.Generator = None) -> dict | None:  # fmt: skip
    """pred, conf, gt: (S, H, W); gt in metres, 0 or out of [near, far] where the sensor is not trusted.

    The target is log median(gt / pred) over trusted pixels, leaving out the model's least confident
    fifth. Returns None when under 5 % of the pixels are usable. `pairs` is a random sample of
    (pred, gt) depths for depth metrics.
    """
    valid = (gt > near) & (gt < far) & torch.isfinite(pred) & (pred > 0)
    if valid.float().mean() < 0.05:
        return None
    use = valid & (conf >= torch.quantile(conf[valid][:: max(1, int(valid.sum()) // 100000)], 0.2))
    ratio = torch.log(gt / pred.clamp_min(1e-6))
    per_frame = torch.full((pred.shape[0],), float("nan"))
    for i in range(pred.shape[0]):
        if use[i].sum() >= 500:
            per_frame[i] = ratio[i][use[i]].median()
    idx = torch.nonzero(use.flatten())[:, 0]
    pick = idx[torch.randint(len(idx), (samples,), generator=generator, device=idx.device)]
    return {
        "log_scale": float(ratio[use].median()),
        "frame_log_scale": per_frame.numpy(),
        "pairs": torch.stack([pred.flatten()[pick], gt.flatten()[pick]]).float().cpu().numpy(),  # (2, samples)
        "valid_fraction": float(valid.float().mean()),
    }


def scale_metrics(pred_log: np.ndarray, target_log: np.ndarray, pairs: np.ndarray) -> dict:
    """pred_log, target_log: (G,). pairs: (G, 2, P) model depth and metric depth samples per group."""
    rel = np.abs(np.exp(pred_log - target_log) - 1)

    def depth(log_s):
        d, gt = np.exp(log_s)[:, None] * pairs[:, 0], pairs[:, 1]
        ratio = np.maximum(d / gt, gt / d)
        return float((np.abs(d - gt) / gt).mean()), float((ratio < 1.25).mean())

    abs_rel, delta = depth(pred_log)
    oracle_abs_rel, oracle_delta = depth(target_log)
    return {
        "groups": int(len(rel)), "scale_err_median": float(np.median(rel)), "scale_err_mean": float(rel.mean()),
        "within_10": float((rel < 0.10).mean()), "within_25": float((rel < 0.25).mean()),
        "abs_rel": abs_rel, "delta_1.25": delta, "oracle_abs_rel": oracle_abs_rel, "oracle_delta_1.25": oracle_delta,
    }  # fmt: skip
