import numpy as np
import pytest

from ra.data.eth3d import ground_truth_points, model_hw, model_intrinsics, thin_prism_fisheye
from ra.eval.pointmap_metrics import accuracy_completeness, apply_similarity, evaluate_pointmap, umeyama


def random_rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def test_umeyama_recovers_a_known_similarity():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(500, 3))
    R, t, s = random_rotation(rng), rng.normal(size=3), 2.7
    dst = s * src @ R.T + t
    s2, R2, t2 = umeyama(src, dst)
    assert s2 == pytest.approx(s) and np.allclose(R2, R) and np.allclose(t2, t)
    assert np.allclose(apply_similarity(src, s2, R2, t2), dst)


def test_umeyama_never_returns_a_reflection():
    rng = np.random.default_rng(1)
    src = rng.normal(size=(200, 3))
    dst = src * np.array([1, 1, -1])  # mirrored: the best proper rotation is not exact
    _, R, _ = umeyama(src, dst)
    assert np.linalg.det(R) == pytest.approx(1.0)


def test_accuracy_and_completeness_are_directional():
    gt = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    pred = np.array([[0.0, 0, 0]])  # covers only half of the ground truth, exactly
    m = accuracy_completeness(pred, gt)
    assert m["acc"] == 0.0 and m["comp"] == pytest.approx(0.5) and m["overall"] == pytest.approx(0.25)


def test_evaluate_pointmap_is_invariant_to_prediction_frame_and_scale():
    rng = np.random.default_rng(2)
    gt = rng.normal(size=(2000, 3))
    noisy = gt + 0.01 * rng.normal(size=gt.shape)
    a = evaluate_pointmap(noisy, gt)
    b = evaluate_pointmap(0.3 * noisy @ random_rotation(rng).T + 5.0, gt)
    assert a["pointwise"] == pytest.approx(b["pointwise"], rel=1e-6)
    assert a["overall"] == pytest.approx(b["overall"], rel=1e-6)
    assert 0.005 < a["pointwise"] < 0.03


def test_fisheye_model_reduces_to_equidistant_projection():
    params = np.array([1000.0, 1000.0, 500.0, 400.0, 0, 0, 0, 0, 0, 0, 0, 0])
    px, py = thin_prism_fisheye(np.array([0.0, 1.0]), np.array([0.0, 0.0]), params)
    assert px[0] == 500.0 and py[0] == 400.0  # the optical axis hits the principal point
    assert px[1] == pytest.approx(500.0 + 1000.0 * np.pi / 4)  # a ray at 45 degrees lands at f * theta


def test_ground_truth_points_on_a_synthetic_plane():
    """A wall 2 m in front of an identity camera: every point must have z = 2 and project back to its pixel."""
    H, W = 280, 518 * 2
    params = np.array([600.0, 600.0, W / 2, H / 2, 0.05, 0.01, 0, 0, 0, 0, 0, 0])
    depth = np.full((H, W), 2.0, dtype=np.float32)
    depth[:, : W // 4] = np.inf
    R, t = np.eye(3), np.zeros(3)
    points, valid = ground_truth_points(depth, params, R, t)
    h, w = model_hw(H, W)
    assert points.shape == (h, w, 3) and 0.5 < valid.mean() < 0.9
    assert np.allclose(points[valid][:, 2], 2.0)
    K = model_intrinsics(params, H, W)
    uv = points[valid] @ K.T
    vs, us = np.nonzero(valid)
    assert np.allclose(uv[:, 0] / uv[:, 2], us, atol=1e-3) and np.allclose(uv[:, 1] / uv[:, 2], vs, atol=1e-3)
