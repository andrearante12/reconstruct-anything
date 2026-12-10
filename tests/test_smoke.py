import pytest
import torch

import ra
from ra import paths


def test_import():
    assert ra.__version__


def test_data_root_is_configured():
    assert paths.WEIGHTS.parent == paths.DATA


@pytest.mark.gpu
def test_cuda_attention_runs():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    x = torch.randn(2, 16, 64, device="cuda")
    attn = torch.nn.MultiheadAttention(64, 4, batch_first=True).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y, _ = attn(x, x, x)
    assert y.shape == x.shape
    assert torch.isfinite(y.float()).all()
