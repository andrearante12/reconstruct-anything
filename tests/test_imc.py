import json
from pathlib import Path

import numpy as np
import pytest

from ra.chunking import plan_chunks, reconstruct, spread_anchors, transform_extrinsics
from ra.eval.imc_maa import pair_errors, quaternion_from_matrix, score_scene

NOTEBOOK = Path.home() / "ra_ref" / "imc2023" / "eval" / "imc2023-evaluation.ipynb"


def random_rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def random_scene(rng, n):
    R = np.stack([random_rotation(rng) for _ in range(n)])
    t = rng.normal(size=(n, 3)) * 3
    return R, t


def official():
    """The organisers' metric functions, executed from their notebook."""
    if not NOTEBOOK.exists():
        pytest.skip(f"{NOTEBOOK} not found")
    cells = ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"] if c["cell_type"] == "code"]
    ns = {}
    for cell in cells[:3]:  # imports, helpers, metric definitions
        exec(cell, ns)
    return ns


def test_matches_the_organisers_code():
    ns = official()
    rng = np.random.default_rng(0)
    R_gt, t_gt = random_scene(rng, 12)
    # a noisy prediction in another world frame and scale, so errors spread over the thresholds
    R_pred = R_gt.copy()
    for k in range(12):  # perturb each rotation by up to 8 degrees
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        angle = np.radians(rng.uniform(0, 8))
        Kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        R_pred[k] = (np.eye(3) + np.sin(angle) * Kx + (1 - np.cos(angle)) * Kx @ Kx) @ R_gt[k]
    t_pred = 2.5 * (t_gt + rng.normal(size=t_gt.shape) * 0.3)

    err_q, err_t = pair_errors(R_gt, t_gt, R_pred, t_pred)
    i, j = np.triu_indices(12, k=1)
    for n, (a, b) in enumerate(zip(i, j)):
        dR_gt, dT_gt = ns["compute_dR_dT"](R_gt[a], t_gt[a], R_gt[b], t_gt[b])
        dR, dT = ns["compute_dR_dT"](R_pred[a], t_pred[a], R_pred[b], t_pred[b])
        q, tt = ns["evaluate_R_t"](dR_gt, dT_gt, dR, dT)
        assert err_q[n] == pytest.approx(q, abs=1e-6) and err_t[n] == pytest.approx(tt, abs=1e-9)
    assert 0.05 < np.mean(err_q < 4) < 0.95  # the test actually exercises the thresholds

    ths_q, ths_t = np.linspace(1, 10, 10), np.geomspace(0.1, 2, 10)
    ours = score_scene({k: (R_gt[k], t_gt[k]) for k in range(12)}, {k: (R_pred[k], t_pred[k]) for k in range(12)}, ths_q, ths_t)
    acc, _, _ = ns["compute_mAA"](np.array(err_q), np.array(err_t), ths_q, ths_t)
    assert ours["maa"] == pytest.approx(float(np.mean(acc)), abs=1e-6)


def test_quaternion_matches_rotation_angle():
    rng = np.random.default_rng(1)
    R = np.stack([random_rotation(rng) for _ in range(20)])
    q = quaternion_from_matrix(R)
    angle = 2 * np.degrees(np.arccos(np.clip(q[:, 0], -1, 1)))
    expected = np.degrees(np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    assert np.allclose(angle, expected, atol=1e-6)


def test_perfect_and_world_transformed_predictions_score_one():
    rng = np.random.default_rng(2)
    R, t = random_scene(rng, 15)
    E = np.concatenate([R, t[..., None]], -1)
    moved = transform_extrinsics(E, 0.37, random_rotation(rng), rng.normal(size=3))
    gt = {k: (R[k], t[k]) for k in range(15)}
    pred = {k: (moved[k, :, :3], moved[k, :, 3]) for k in range(15)}
    ths = np.linspace(1, 10, 10), np.geomspace(0.05, 0.5, 10)
    assert score_scene(gt, gt, *ths)["maa"] == 1.0
    assert score_scene(gt, pred, *ths)["maa"] == 1.0


def test_transform_extrinsics_keeps_projections():
    rng = np.random.default_rng(3)
    R, t = random_scene(rng, 4)
    E = np.concatenate([R, t[..., None]], -1)
    X = rng.normal(size=(50, 3))
    s, Rw, tw = 2.0, random_rotation(rng), rng.normal(size=3)
    E2 = transform_extrinsics(E, s, Rw, tw)
    X2 = s * X @ Rw.T + tw
    for k in range(4):
        cam = X @ E[k, :, :3].T + E[k, :, 3]
        cam2 = X2 @ E2[k, :, :3].T + E2[k, :, 3]
        assert np.allclose(cam2, s * cam)


def test_plan_chunks_covers_every_frame_once_besides_anchors():
    anchors = spread_anchors(100, 6)
    chunks = plan_chunks(100, 24, anchors)
    assert all(c[: len(anchors)] == anchors and len(c) <= 24 for c in chunks)
    new = [i for c in chunks for i in c[len(anchors) :]]
    assert sorted(new + anchors) == list(range(100))
    assert plan_chunks(20, 24, anchors) == [list(range(20))]


def test_reconstruct_recovers_a_scene_seen_in_differently_scaled_chunks():
    """Fake model: each chunk is returned exactly, but in its first camera's frame at a random scale."""
    rng = np.random.default_rng(4)
    n = 70
    R, t = random_scene(rng, n)
    E = np.concatenate([R, t[..., None]], -1)
    world_points = rng.normal(size=(n, 6, 8, 3)) * 2  # what each frame "sees"

    def predict(idx):
        f = idx[0]
        s = rng.uniform(0.2, 5)
        pts = s * (world_points[idx] @ R[f].T + t[f])
        return transform_extrinsics(E[idx], s, R[f], s * t[f]), pts, rng.uniform(size=pts.shape[:-1])

    out = reconstruct(predict, lambda idx: idx, n, chunk_size=16, n_anchors=4)
    assert len(out["chunks"]) > 3 and not np.isnan(out["extrinsics"]).any()
    gt = {k: (R[k], t[k]) for k in range(n)}
    pred = {k: (out["extrinsics"][k, :, :3], out["extrinsics"][k, :, 3]) for k in range(n)}
    assert score_scene(gt, pred, np.linspace(0.2, 2, 10), np.geomspace(1e-3, 1e-2, 10))["maa"] == 1.0


def test_windows_recover_a_scene_and_ordering_groups_similar_images():
    from ra.chunking import plan_windows, reconstruct_windows, similarity_order

    rng = np.random.default_rng(5)
    n = 61
    # descriptors drift smoothly along a hidden 1D path; the ordering should recover it (up to reversal)
    path = rng.permutation(n)
    desc = np.stack([np.cos(path / 15.0), np.sin(path / 15.0), 0.05 * rng.normal(size=n)], 1)
    desc /= np.linalg.norm(desc, axis=1, keepdims=True)
    order = similarity_order(desc)
    rank = np.argsort(path)
    assert abs(np.corrcoef(np.arange(n), np.argsort(order)[rank])[0, 1]) > 0.95

    windows = plan_windows(order, 16, 5)
    assert sorted(set(f for w in windows for f in w)) == list(range(n)) and all(len(w) == 16 for w in windows)

    R, t = random_scene(rng, n)
    E = np.concatenate([R, t[..., None]], -1)
    world_points = rng.normal(size=(n, 6, 8, 3)) * 2

    def predict(idx):
        f, s = idx[0], rng.uniform(0.2, 5)
        pts = s * (world_points[idx] @ R[f].T + t[f])
        return transform_extrinsics(E[idx], s, R[f], s * t[f]), pts, rng.uniform(size=pts.shape[:-1])

    out = reconstruct_windows(predict, lambda idx: np.array(idx), order, 16, 5)
    gt = {k: (R[k], t[k]) for k in range(n)}
    pred = {k: (out["extrinsics"][k, :, :3], out["extrinsics"][k, :, 3]) for k in range(n)}
    assert score_scene(gt, pred, np.linspace(0.2, 2, 10), np.geomspace(1e-3, 1e-2, 10))["maa"] == 1.0
