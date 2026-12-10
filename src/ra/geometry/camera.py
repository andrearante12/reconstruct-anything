"""Convert the model's 9-number pose encoding into camera matrices, and unproject depth with them.

Conventions: extrinsics map world points to camera points (x_cam = R @ x_world + t), OpenCV axes
(x right, y down, z forward). The world frame is the first camera's frame.
"""

import torch


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Quaternions (..., 4) in (x, y, z, w) order, not necessarily unit length -> rotations (..., 3, 3)."""
    x, y, z, w = q.unbind(-1)
    s = 2.0 / (q * q).sum(-1)
    rows = [
        1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w),
        s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w),
        s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y),
    ]  # fmt: skip
    return torch.stack(rows, dim=-1).unflatten(-1, (3, 3))


def decode_pose(pose_enc: torch.Tensor, image_hw: tuple) -> tuple:
    """pose_enc (..., 9) = [translation 3, quaternion 4, fov_h, fov_w] -> (extrinsics (..., 3, 4), intrinsics (..., 3, 3)).

    Focal lengths come from the fields of view; the principal point is assumed at the image centre.
    """
    H, W = image_hw
    t, q, fov_h, fov_w = pose_enc[..., :3], pose_enc[..., 3:7], pose_enc[..., 7], pose_enc[..., 8]
    extrinsics = torch.cat([quat_to_rotmat(q), t[..., None]], dim=-1)
    K = pose_enc.new_zeros(pose_enc.shape[:-1] + (3, 3))
    K[..., 0, 0] = (W / 2) / torch.tan(fov_w / 2)
    K[..., 1, 1] = (H / 2) / torch.tan(fov_h / 2)
    K[..., 0, 2] = W / 2
    K[..., 1, 2] = H / 2
    K[..., 2, 2] = 1
    return extrinsics, K


def camera_centres(extrinsics: torch.Tensor) -> torch.Tensor:
    """Camera positions in the world frame, (..., 3)."""
    R, t = extrinsics[..., :3, :3], extrinsics[..., :3, 3]
    return -(R.transpose(-1, -2) @ t[..., None])[..., 0]


def unproject_depth(depth: torch.Tensor, extrinsics: torch.Tensor, intrinsics: torch.Tensor) -> torch.Tensor:
    """depth (..., H, W) with cameras (..., 3, 4) and (..., 3, 3) -> world points (..., H, W, 3).

    Pixel (u, v) is taken at integer coordinates, matching the reference implementation.
    """
    H, W = depth.shape[-2:]
    v, u = torch.meshgrid(
        torch.arange(H, device=depth.device, dtype=depth.dtype),
        torch.arange(W, device=depth.device, dtype=depth.dtype),
        indexing="ij",
    )
    fx, fy = intrinsics[..., 0, 0, None, None], intrinsics[..., 1, 1, None, None]
    cx, cy = intrinsics[..., 0, 2, None, None], intrinsics[..., 1, 2, None, None]
    cam = torch.stack([(u - cx) * depth / fx, (v - cy) * depth / fy, depth], dim=-1)  # (..., H, W, 3)
    R, t = extrinsics[..., :3, :3], extrinsics[..., :3, 3]
    # x_world = R^T (x_cam - t); written for row vectors: (x_cam - t) @ R
    return (cam - t[..., None, None, :]) @ R[..., None, :, :]
