"""Metric scale: target, metrics, RGB-D pairing and the head. No weights or GPU needed."""

import numpy as np
import torch

from ra.data.rgbd import associate, sample_groups
from ra.model.scale_head import ScaleHead
from ra.scale import scale_metrics, scale_target


def test_target_recovers_a_known_scale():
    g = torch.Generator().manual_seed(0)
    pred = torch.rand(3, 60, 80, generator=g) + 0.5
    gt = 2.5 * pred * (1 + 0.01 * torch.randn(3, 60, 80, generator=g))
    gt[0, :20] = 0  # sensor holes
    gt[1, :10] = 100  # beyond the trusted range
    target = scale_target(pred, torch.ones_like(pred), gt, near=0.3, far=10.0, samples=500, generator=g)
    assert abs(np.exp(target["log_scale"]) - 2.5) < 0.02
    assert np.allclose(np.exp(target["frame_log_scale"]), 2.5, atol=0.03)
    assert target["pairs"].shape == (2, 500) and (target["pairs"][1] > 0.3).all() and (target["pairs"][1] < 10).all()


def test_target_is_none_without_valid_depth():
    pred = torch.ones(2, 30, 40)
    assert scale_target(pred, pred, torch.zeros_like(pred), 0.3, 4.0) is None


def test_metrics_are_perfect_for_the_true_scale_and_degrade_with_error():
    rng = np.random.default_rng(0)
    target = rng.normal(size=5)
    pred_depth = rng.uniform(0.5, 2, size=(5, 100))
    pairs = np.stack([pred_depth, np.exp(target)[:, None] * pred_depth], 1)
    exact = scale_metrics(target, target, pairs)
    assert exact["scale_err_median"] == 0 and exact["abs_rel"] < 1e-9 and exact["delta_1.25"] == 1
    off = scale_metrics(target + np.log(1.5), target, pairs)
    assert abs(off["scale_err_median"] - 0.5) < 1e-6 and abs(off["abs_rel"] - 0.5) < 1e-6
    assert off["within_25"] == 0 and off["delta_1.25"] == 0 and off["oracle_abs_rel"] < 1e-9


def test_associate_pairs_nearest_stamps_once():
    rgb = [0.00, 0.033, 0.066, 0.50]
    depth = [0.001, 0.034, 0.30]
    assert associate(rgb, depth) == [(0, 0), (1, 1)]


def test_sample_groups_stay_inside_the_sequence():
    stamps = np.arange(300) / 30.0
    groups = sample_groups(stamps, 50, np.random.default_rng(0))
    assert len(groups) == 50
    for g in groups:
        assert 8 <= len(g) <= 24 and g[0] >= 0 and g[-1] < 300
        assert len(set(np.diff(g))) == 1 and 3 <= g[1] - g[0] <= 30  # 0.1-1 s at 30 Hz


def test_head_shape_and_offset():
    head = ScaleHead(32, width=16, depth=1, heads=2).eval()
    with torch.no_grad():
        head.offset.fill_(1.5)
        for layer in head.out:
            if hasattr(layer, "weight") and layer.weight.dim() == 2:
                last = layer
        last.weight.zero_()
        last.bias.zero_()
        out = head(torch.randn(4, 9, 32))
    assert out.shape == (4,) and torch.allclose(out, torch.full((4,), 1.5))
