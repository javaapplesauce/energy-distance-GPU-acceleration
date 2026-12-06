import torch

from edgpu.svd import align_signs, cloud_svd, query_svd


def test_values_match_svdvals():
    torch.manual_seed(0)
    x = torch.randn(9, 16)
    s, v = cloud_svd(x, 3, centre=False)
    assert torch.allclose(s, torch.linalg.svdvals(x.double())[:3])
    assert torch.allclose(v @ v.T, torch.eye(3, dtype=torch.float64), atol=1e-10)


def test_centring_removes_the_mean():
    torch.manual_seed(0)
    x = torch.randn(9, 16)
    s_shift, _ = cloud_svd(x + 100.0, 3, centre=True)
    s, _ = cloud_svd(x, 3, centre=True)
    assert torch.allclose(s_shift, s, atol=1e-8)


def test_short_cloud_is_padded():
    s, v = cloud_svd(torch.randn(3, 8), 5, centre=True)  # centred rank is at most 2
    assert s.shape == (5,) and v.shape == (5, 8)
    assert torch.all(s[3:] == 0) and torch.all(v[3:] == 0)


def test_align_signs_undoes_random_flips():
    torch.manual_seed(0)
    base = torch.nn.functional.normalize(torch.randn(16), dim=0)
    v = base + 0.1 * torch.randn(50, 1, 16)
    signs = torch.where(torch.rand(50, 1, 1) < 0.5, -1.0, 1.0)
    aligned = align_signs(v * signs)
    assert torch.allclose(aligned, align_signs(v))
    assert torch.all(aligned[:, 0] @ base > 0) or torch.all(aligned[:, 0] @ base < 0)


def test_query_svd_shapes():
    clouds = [torch.randn(n, 8) for n in (3, 5, 12)]
    out = query_svd(clouds, k_values=4, k_vectors=2, centre=True)
    assert out["values"].shape == (3, 4) and out["vectors"].shape == (3, 2, 8)
