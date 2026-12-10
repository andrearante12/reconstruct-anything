import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from ra.data.co3d import pytorch3d_to_opencv
from ra.eval.pose_auc import auc, relative_pose_errors, summarise
from ra.geometry.camera import quat_to_rotmat

OFFICIAL_EVAL = Path.home() / "ra_ref" / "vggt_eval" / "evaluation"


def random_poses(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    R = quat_to_rotmat(torch.randn(n, 4, generator=g, dtype=torch.float64))
    t = torch.randn(n, 3, 1, generator=g, dtype=torch.float64)
    return torch.cat([R, t], dim=-1)


def rot_z(deg):
    a = np.deg2rad(deg)
    return torch.tensor([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]], dtype=torch.float64)


def test_perfect_prediction_scores_one():
    gt = random_poses(10)
    rot, trans = relative_pose_errors(gt, gt)
    assert rot.shape == trans.shape == (45,)
    assert rot.max() < 1e-5 and trans.max() < 1e-5
    assert auc(rot, trans, 30) == 1.0


def test_known_rotation_error():
    """Two cameras at the same place; the prediction turns the second by 10 degrees."""
    gt = torch.stack([torch.eye(3, 4, dtype=torch.float64)] * 2)
    gt[1, 0, 3] = 1.0
    pred = gt.clone()
    pred[1, :3, :3] = rot_z(10)
    rot, _ = relative_pose_errors(pred, gt)
    assert rot[0] == pytest.approx(10.0, abs=1e-6)


def test_known_translation_error_and_sign_ambiguity():
    gt = torch.stack([torch.eye(3, 4, dtype=torch.float64)] * 2)
    gt[1, :3, 3] = torch.tensor([1.0, 0.0, 0.0])
    pred = gt.clone()
    pred[1, :3, 3] = torch.tensor([np.cos(np.deg2rad(20)), np.sin(np.deg2rad(20)), 0.0])
    assert relative_pose_errors(pred, gt)[1][0] == pytest.approx(20.0, abs=1e-6)
    pred[1, :3, 3] *= -3.0  # opposite direction and a different length: still 20 degrees
    assert relative_pose_errors(pred, gt)[1][0] == pytest.approx(20.0, abs=1e-6)


def test_invariant_to_world_frame_and_scale():
    gt = random_poses(8, seed=1)
    noise = random_poses(8, seed=2)
    pred = gt.clone()
    pred[:, :3, 3] += 0.05 * noise[:, :3, 3]
    base = relative_pose_errors(pred, gt)

    # re-express the prediction in another world frame, at another scale
    G = torch.eye(4, dtype=torch.float64)
    G[:3] = random_poses(1, seed=3)[0]
    moved = torch.cat([pred, torch.tensor([[[0, 0, 0, 1.0]]]).expand(8, 1, 4)], dim=1) @ G
    moved = moved[:, :3].clone()
    moved[:, :3, 3] *= 2.5
    again = relative_pose_errors(moved, gt)
    assert np.allclose(base[0], again[0], atol=1e-4) and np.allclose(base[1], again[1], atol=1e-4)


def test_auc_values():
    r = np.array([0.5, 0.5, 100.0, 100.0])
    t = np.zeros(4)
    assert auc(r, t, 30) == pytest.approx(0.5)
    # error 10.5 counts for thresholds 11..30, i.e. 20 of 30
    assert auc(np.array([10.5]), np.array([3.0]), 30) == pytest.approx(20 / 30)
    assert auc(np.array([3.0]), np.array([10.5]), 30) == pytest.approx(20 / 30)
    s = summarise({"a": (np.array([0.5]), np.array([0.5])), "b": (np.array([99.0]), np.array([0.0]))})
    assert s["mean"]["auc@30"] == pytest.approx(0.5)


def test_pytorch3d_conversion_gives_a_rotation():
    R = random_poses(1)[0, :3, :3].T.numpy()  # any rotation, as PyTorch3D would store it
    E = pytorch3d_to_opencv(R, [0.1, 0.2, 3.0])
    assert np.allclose(E[:, :3] @ E[:, :3].T, np.eye(3), atol=1e-9)
    assert np.linalg.det(E[:, :3]) == pytest.approx(1.0)
    assert np.allclose(E[:, 3], [-0.1, -0.2, 3.0])  # depth axis is shared by both conventions


@pytest.mark.skipif(not OFFICIAL_EVAL.exists(), reason="official evaluation branch not checked out")
def test_matches_official_metric_code():
    """Our errors and AUC against the functions in the reference repository's evaluation script."""
    sys.path.insert(0, str(OFFICIAL_EVAL.parent))
    sys.path.insert(0, str(OFFICIAL_EVAL))
    sys.modules.setdefault("ba", types.SimpleNamespace(run_vggt_with_ba=None))  # optional BA dependency
    import test_co3d as official

    all_r, all_t = [], []
    for seed in range(20):
        gt = random_poses(10, seed=seed)
        pred = gt.clone()
        noise = random_poses(10, seed=100 + seed)
        w = 0.02 * (seed + 1)
        pred[:, :3, 3] += w * noise[:, :3, 3]
        pred[:, :3, :3] = pred[:, :3, :3] @ torch.matrix_exp(w * (noise[:, :3, :3] - noise[:, :3, :3].transpose(1, 2)))
        rot, trans = relative_pose_errors(pred, gt)

        row = torch.tensor([[[0, 0, 0, 1.0]]], dtype=torch.float64).expand(10, 1, 4)
        ref_r, ref_t = official.se3_to_relative_pose_error(torch.cat([pred, row], 1), torch.cat([gt, row], 1), 10)
        assert np.allclose(rot, ref_r.numpy(), atol=1e-4)
        assert np.allclose(trans, ref_t.numpy(), atol=1e-4)
        all_r.append(rot)
        all_t.append(trans)

    r, t = np.concatenate(all_r), np.concatenate(all_t)
    for threshold in (30, 15, 5, 3):
        assert auc(r, t, threshold) == pytest.approx(official.calculate_auc_np(r, t, threshold)[0], abs=1e-9)
