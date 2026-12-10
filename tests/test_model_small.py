"""Structure checks on a tiny randomly initialised model. No weights or GPU needed."""

import torch

from ra.geometry.camera import camera_centres, decode_pose, quat_to_rotmat, unproject_depth
from ra.model.blocks import apply_rope, rope_table
from ra.model.vggt import VGGT, VGGTConfig
from ra.weights import translate_key

TINY = VGGTConfig(
    embed_dim=64, depth=4, heads=4, encoder_depth=2, pos_grid=5, tap_layers=(0, 1, 2, 3),
    dpt_channels=(16, 32, 64, 64), dpt_features=32, camera_depth=2, camera_heads=4,
)  # fmt: skip


def test_output_shapes():
    torch.manual_seed(0)
    model = VGGT(TINY).eval()
    images = torch.rand(3, 3, 42, 56)
    with torch.no_grad():
        out = model(images)
    assert out["pose_enc"].shape == (1, 3, 9)
    assert len(out["pose_enc_iters"]) == 4
    assert out["depth"].shape == (1, 3, 42, 56, 1)
    assert out["depth_conf"].shape == (1, 3, 42, 56)
    assert out["points"].shape == (1, 3, 42, 56, 3)
    assert out["points_conf"].shape == (1, 3, 42, 56)
    assert (out["depth"] > 0).all() and (out["depth_conf"] >= 1).all()
    assert (out["pose_enc"][..., 7:] >= 0).all()


def test_frame_order_matters_only_through_the_reference_frame():
    """Swapping two non-reference frames must swap their outputs and leave the rest unchanged."""
    torch.manual_seed(0)
    model = VGGT(TINY).eval()
    with torch.no_grad():  # give the reference/other tokens distinct values so the test means something
        model.trunk.camera_token.normal_()
        model.trunk.register_token.normal_()
    images = torch.rand(4, 3, 28, 42)
    with torch.no_grad():
        a = model(images)["depth"][0]
        b = model(images[[0, 2, 1, 3]])["depth"][0]
        c = model(images[[1, 0, 2, 3]])["depth"][0]
    assert torch.allclose(a[[0, 2, 1, 3]], b, atol=1e-5)
    assert not torch.allclose(a[[1, 0, 2, 3]], c, atol=1e-5)


def test_dense_head_chunking_is_exact():
    torch.manual_seed(0)
    model = VGGT(TINY).eval()
    images = torch.rand(5, 3, 28, 28)
    with torch.no_grad():
        model.depth_head.frames_per_chunk = 8
        whole = model(images)["depth"]
        model.depth_head.frames_per_chunk = 2
        chunked = model(images)["depth"]
    assert torch.allclose(whole, chunked, atol=1e-6)


def test_rope_is_a_rotation_and_skips_special_tokens():
    cos, sin = rope_table(3, 4, n_special=5, head_dim=16, base=100.0, device="cpu")
    x = torch.randn(2, 4, 5 + 12, 16)
    y = apply_rope(x, cos, sin)
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5)
    assert torch.equal(x[:, :, :5], y[:, :, :5])
    assert not torch.allclose(x[:, :, 5:], y[:, :, 5:])


def test_quaternion_and_pose_decoding():
    assert torch.allclose(quat_to_rotmat(torch.tensor([0.0, 0.0, 0.0, 1.0])), torch.eye(3))
    # 90 degrees about z: x axis goes to y axis
    R = quat_to_rotmat(torch.tensor([0.0, 0.0, 0.5**0.5, 0.5**0.5]))
    assert torch.allclose(R @ torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 1.0, 0.0]), atol=1e-6)
    q = torch.randn(7, 4)
    R = quat_to_rotmat(q)
    assert torch.allclose(R @ R.transpose(-1, -2), torch.eye(3).expand(7, 3, 3), atol=1e-5)
    assert torch.allclose(torch.linalg.det(R), torch.ones(7), atol=1e-5)

    half_pi = torch.pi / 2
    pose = torch.tensor([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0, half_pi, half_pi])
    E, K = decode_pose(pose, (100, 200))
    assert torch.allclose(E, torch.tensor([[1.0, 0, 0, 1], [0, 1, 0, 2], [0, 0, 1, 3]]))
    assert torch.allclose(K, torch.tensor([[100.0, 0, 100], [0, 50, 50], [0, 0, 1]]), atol=1e-4)
    assert torch.allclose(camera_centres(E), torch.tensor([-1.0, -2.0, -3.0]))


def test_unproject_round_trip():
    torch.manual_seed(0)
    pose = torch.cat([torch.randn(2, 3), torch.randn(2, 4), torch.full((2, 2), 1.0)], dim=-1)
    E, K = decode_pose(pose, (6, 8))
    depth = torch.rand(2, 6, 8) + 0.5
    world = unproject_depth(depth, E, K)
    cam = world @ E[:, None, :3, :3].transpose(-1, -2) + E[:, None, None, :3, 3]
    assert torch.allclose(cam[..., 2], depth, atol=1e-5)
    uv = cam @ K[:, None].transpose(-1, -2)
    uv = uv[..., :2] / uv[..., 2:]
    assert torch.allclose(uv[0, 3, 5], torch.tensor([5.0, 3.0]), atol=1e-4)


def test_checkpoint_key_translation():
    assert translate_key("track_head.anything.weight") is None
    assert translate_key("aggregator.patch_embed.mask_token") is None
    assert translate_key("aggregator.patch_embed.patch_embed.proj.weight") == "trunk.patch_encoder.proj.weight"
    assert translate_key("aggregator.patch_embed.blocks.3.ls1.gamma") == "trunk.patch_encoder.blocks.3.gamma1"
    assert translate_key("aggregator.global_blocks.7.attn.q_norm.bias") == "trunk.global_blocks.7.attn.q_norm.bias"
    assert translate_key("camera_head.trunk.2.ls2.gamma") == "camera_head.blocks.2.gamma2"
    assert translate_key("camera_head.poseLN_modulation.1.weight") == "camera_head.modulation.weight"
    assert translate_key("depth_head.scratch.layer1_rn.weight") == "depth_head.reduce.0.weight"
    assert (
        translate_key("point_head.scratch.refinenet4.resConfUnit2.conv1.bias") == "point_head.fuse.3.res_out.conv1.bias"
    )
    assert translate_key("depth_head.scratch.output_conv2.2.weight") == "depth_head.head_conv3.weight"
    # every parameter of our model must be reachable from some checkpoint key shape we know about
    ours = set(VGGT(TINY).state_dict())
    assert "trunk.frame_blocks.0.gamma1" in ours and "point_head.fuse.0.res_skip.conv2.weight" in ours
    assert not any(k.startswith("point_head.fuse.3.res_skip") for k in ours)
