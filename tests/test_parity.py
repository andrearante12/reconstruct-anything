"""Compare our model, loaded with the released weights, against activations dumped from the official code.

Needs the weights and the oracle files (scripts/dump_oracle.py). Runs in float32 on CPU and takes a few
minutes. Skipped automatically when those files are absent.
"""

import pytest
import torch

from ra import paths
from ra.data.images import load_images
from ra.geometry.camera import decode_pose, unproject_depth

CHECKPOINT = paths.WEIGHTS / "VGGT-1B" / "model.safetensors"
SCENES = ["kitchen4", "room3", "kitchen2_square", "single"]

pytestmark = [
    pytest.mark.oracle,
    pytest.mark.skipif(
        not CHECKPOINT.exists() or not all((paths.ORACLE / f"{s}.pt").exists() for s in SCENES),
        reason="released weights or oracle dumps not present",
    ),
]


def rel_err(ours: torch.Tensor, ref: torch.Tensor) -> float:
    return ((ours.float() - ref.float()).norm() / ref.float().norm()).item()


@pytest.fixture(scope="session")
def model():
    from ra.weights import load_pretrained

    return load_pretrained(CHECKPOINT)  # strict load: fails if any parameter is missing or unused


@pytest.fixture(scope="session", params=SCENES)
def oracle(request):
    return torch.load(paths.ORACLE / f"{request.param}.pt", weights_only=True)


@pytest.fixture(scope="session")
def ours(model, oracle):
    """One full forward pass per scene, shared by the end-to-end tests."""
    with torch.no_grad():
        return model(oracle["images"])


def test_image_loading(oracle):
    if oracle["mode"] != "crop":
        pytest.skip("we only implement the default crop preprocessing")
    assert torch.equal(load_images(oracle["files"]), oracle["images"])


def test_patch_encoder(model, oracle):
    trunk = model.trunk
    with torch.no_grad():
        tokens = trunk.patch_encoder((oracle["images"] - trunk.mean) / trunk.std)
    assert rel_err(tokens, oracle["patch_tokens"]) < 1e-4


def test_trunk(model, oracle):
    with torch.no_grad():
        taps = model.trunk(oracle["images"][None])
    assert sorted(taps) == sorted(oracle["taps"])
    for layer, ref in oracle["taps"].items():
        assert taps[layer].shape == ref.shape
        assert rel_err(taps[layer], ref) < 1e-3, f"layer {layer}"


def test_camera_head_alone(model, oracle):
    """Fed the official trunk output, so errors here are the head's own."""
    with torch.no_grad():
        iters = model.camera_head(oracle["taps"][23])
    assert len(iters) == len(oracle["pose_enc_iters"])
    for ours_i, ref in zip(iters, oracle["pose_enc_iters"]):
        assert torch.allclose(ours_i, ref, atol=1e-4, rtol=1e-4)


def test_dense_heads_alone(model, oracle):
    hw = oracle["images"].shape[-2:]
    start = model.trunk.patch_start
    with torch.no_grad():
        depth, depth_conf = model.depth_head(oracle["taps"], hw, start)
        points, points_conf = model.point_head(oracle["taps"], hw, start)
    assert rel_err(depth, oracle["depth"]) < 1e-4
    assert rel_err(depth_conf, oracle["depth_conf"]) < 1e-4
    assert rel_err(points, oracle["points"]) < 1e-4
    assert rel_err(points_conf, oracle["points_conf"]) < 1e-4


def test_end_to_end(ours, oracle):
    assert torch.allclose(ours["pose_enc"], oracle["pose_enc_iters"][-1], atol=2e-3, rtol=2e-3)
    assert rel_err(ours["depth"], oracle["depth"]) < 2e-3
    assert rel_err(ours["points"], oracle["points"]) < 2e-3
    assert rel_err(ours["depth_conf"], oracle["depth_conf"]) < 1e-2
    assert rel_err(ours["points_conf"], oracle["points_conf"]) < 1e-2


def test_geometry_matches_official(oracle):
    """Our pose decoding and unprojection, applied to the official network outputs."""
    hw = oracle["images"].shape[-2:]
    E, K = decode_pose(oracle["pose_enc_iters"][-1], hw)
    assert torch.allclose(E, oracle["extrinsics"], atol=1e-6)
    assert torch.allclose(K, oracle["intrinsics"], atol=1e-3)
    world = unproject_depth(oracle["depth"][0, ..., 0], E[0], K[0])
    assert rel_err(world, oracle["unprojected"]) < 1e-5


def test_first_camera_is_identity(ours, oracle):
    E, _ = decode_pose(ours["pose_enc"], oracle["images"].shape[-2:])
    identity = torch.eye(3, 4)
    assert torch.allclose(E[0, 0], identity, atol=2e-2)
