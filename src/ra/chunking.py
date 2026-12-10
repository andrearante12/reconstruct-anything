"""Reconstruct scenes with more images than fit in one forward pass.

On 8 GB the model takes about 25 frames at once. Larger scenes are split into chunks that all share the
same few anchor frames, with anchor 0 first in every chunk. The model expresses every output in the first
frame's camera coordinates, so all chunks already share one coordinate frame up to scale (and up to the
model's error). A similarity transform fitted on the anchors' predicted 3D points (Umeyama, confident
pixels only) maps each chunk onto the first chunk. Chunks are aligned to the first chunk directly, never
to each other, so errors do not accumulate along a chain.
"""

import numpy as np

from ra.eval.pointmap_metrics import umeyama


def plan_chunks(n: int, chunk_size: int, anchors: list) -> list:
    """Indices 0..n-1 -> list of chunks (index lists). Each chunk is `anchors` followed by new frames."""
    if n <= chunk_size:
        return [list(range(n))]
    assert 0 < len(anchors) < chunk_size
    rest = [i for i in range(n) if i not in set(anchors)]
    step = chunk_size - len(anchors)
    k = -(-len(rest) // step)  # number of chunks; spread frames evenly over them
    return [list(anchors) + rest[c * len(rest) // k : (c + 1) * len(rest) // k] for c in range(k)]


def spread_anchors(n: int, count: int) -> list:
    """`count` indices spread evenly over 0..n-1, starting at 0."""
    return sorted({round(x) for x in np.linspace(0, n - 1, count)})


def sample_points(points: np.ndarray, conf: np.ndarray, keep: float = 0.5, max_points: int = 50000, seed: int = 0):
    """Flat indices of the most confident pixels (top `keep` fraction), randomly subsampled to `max_points`."""
    conf = conf.reshape(-1)
    idx = np.nonzero(conf >= np.quantile(conf, 1 - keep))[0]
    if len(idx) > max_points:
        idx = np.random.default_rng(seed).choice(idx, max_points, replace=False)
    return idx


def transform_extrinsics(E: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """World-to-camera (..., 3, 4) in frame A -> frame B, where x_B = s R x_A + t.

    The camera frame is rescaled by s as well, so the result is again a rigid world-to-camera transform.
    """
    Rc, tc = E[..., :3, :3], E[..., :3, 3]
    R_new = Rc @ R.T
    t_new = s * tc - (R_new @ t[:, None])[..., 0]
    return np.concatenate([R_new, t_new[..., None]], -1)


def reconstruct(predict, load, n: int, chunk_size: int = 24, n_anchors: int = 6, anchors: list | None = None) -> dict:
    """predict(images) -> (extrinsics (S, 3, 4), points (S, H, W, 3), conf (S, H, W)) as numpy;
    load(indices) -> images for those frames, all the same size in every call (the anchors' pixels are
    compared across chunks, so padding must not depend on which frames are in a chunk).

    Returns {"extrinsics": (n, 3, 4) in the first chunk's frame, "chunks": [...], "alignment": [...]}.
    """
    anchors = anchors if anchors is not None else spread_anchors(n, n_anchors)
    chunks = plan_chunks(n, chunk_size, anchors)
    extrinsics = np.full((n, 3, 4), np.nan)
    ref_points, alignment = None, []
    for c, idx in enumerate(chunks):
        E, points, conf = predict(load(idx))
        if c == 0:
            extrinsics[idx] = E
            if len(chunks) > 1:
                a = len(anchors)
                pick = sample_points(points[:a], conf[:a])
                ref_points = points[:a].reshape(-1, 3)[pick]
            continue
        a = len(anchors)
        src = points[:a].reshape(-1, 3)[pick]  # same pixels as in the first chunk
        s, R, t = umeyama(src, ref_points)
        residual = np.linalg.norm(s * src @ R.T + t - ref_points, axis=-1)
        alignment.append({"scale": float(s), "rotation_deg": float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))),
                          "median_residual": float(np.median(residual)), "ref_extent": float(np.median(np.linalg.norm(ref_points - ref_points.mean(0), axis=-1)))})  # fmt: skip
        new = [i for i in idx if i not in set(anchors)]
        extrinsics[new] = transform_extrinsics(E[a:], s, R, t)
    return {"extrinsics": extrinsics, "chunks": chunks, "alignment": alignment}


# --- Ordered windows -------------------------------------------------------------------------------
# Anchors spread over a large site often share no view with a chunk's other frames, and the model then
# places them inconsistently from chunk to chunk. The alternative below orders images so that neighbours
# look alike, cuts overlapping windows along that order, and aligns each window to the frames it shares
# with windows already placed.


def similarity_order(desc: np.ndarray, k: int = 10) -> np.ndarray:
    """Order images so that similar ones are adjacent: spectral ordering (Fiedler vector) of a k-nearest-
    neighbour graph on L2-normalised global descriptors (n, D)."""
    n = len(desc)
    if n <= 2:
        return np.arange(n)
    S = np.clip(desc @ desc.T, 0, None)
    np.fill_diagonal(S, 0)
    W = np.zeros_like(S)
    nn = np.argsort(-S, axis=1)[:, : min(k, n - 1)]
    rows = np.repeat(np.arange(n), nn.shape[1])
    W[rows, nn.ravel()] = S[rows, nn.ravel()]
    W = np.maximum(W, W.T) + 1e-3 * S  # weak links keep the graph connected
    d = W.sum(1)
    L = np.eye(n) - W / np.sqrt(np.outer(d, d))
    _, V = np.linalg.eigh(L)
    return np.argsort(V[:, 1] / np.sqrt(d))


def plan_windows(order: np.ndarray, chunk_size: int, overlap: int) -> list:
    n = len(order)
    if n <= chunk_size:
        return [list(order)]
    step = chunk_size - overlap
    starts = list(range(0, n - chunk_size, step)) + [n - chunk_size]
    return [list(order[s : s + chunk_size]) for s in starts]


def reconstruct_windows(predict, load, order: np.ndarray, chunk_size: int = 24, overlap: int = 8, points_per_frame: int = 5000) -> dict:
    """Same interface as reconstruct(), but frames come in windows along `order`; each window is aligned
    (Umeyama on predicted points) to the frames it shares with windows already placed."""
    n = len(order)
    windows = plan_windows(order, chunk_size, overlap)
    extrinsics = np.full((n, 3, 4), np.nan)
    placed = {}  # frame -> (pixel indices, points in the global frame)
    alignment = []
    for w in windows:
        E, P, C = predict(load(w))
        shared = [k for k, f in enumerate(w) if f in placed]
        if not shared:
            s, R, t = 1.0, np.eye(3), np.zeros(3)
        else:
            src = np.concatenate([P[k].reshape(-1, 3)[placed[w[k]][0]] for k in shared])
            dst = np.concatenate([placed[w[k]][1] for k in shared])
            s, R, t = umeyama(src, dst)
            residual = np.linalg.norm(s * src @ R.T + t - dst, axis=-1)
            alignment.append({"shared": len(shared), "scale": float(s), "median_residual": float(np.median(residual)),
                              "extent": float(np.median(np.linalg.norm(dst - dst.mean(0), axis=-1)))})  # fmt: skip
        for k, f in enumerate(w):
            if f in placed:
                continue
            extrinsics[f] = transform_extrinsics(E[k], s, R, t)
            pick = sample_points(P[k], C[k], max_points=points_per_frame, seed=int(f))
            placed[f] = (pick, s * P[k].reshape(-1, 3)[pick] @ R.T + t)
    return {"extrinsics": extrinsics, "chunks": windows, "alignment": alignment}
