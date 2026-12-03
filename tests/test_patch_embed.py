import pytest

torch = pytest.importorskip("torch")

from vlm_trash.inference import linear_patch_embed  # noqa: E402


def test_linear_patch_embed_matches_non_overlapping_conv3d():
    torch.manual_seed(0)
    conv = torch.nn.Conv3d(3, 8, kernel_size=(2, 4, 4), stride=(2, 4, 4), bias=True)
    x = torch.randn(5, 3, 2, 4, 4)
    linear = linear_patch_embed(conv)
    assert linear.weight.dtype == conv.weight.dtype
    torch.testing.assert_close(linear(x), conv(x), rtol=1e-5, atol=1e-5)


def test_linear_patch_embed_rejects_overlapping_conv():
    with pytest.raises(ValueError, match="non-overlapping"):
        linear_patch_embed(torch.nn.Conv3d(3, 8, kernel_size=(2, 4, 4), stride=(1, 2, 2)))
