"""Simulation checks indexing/reduction only; CUDA tests check the real interop path."""
import os
import subprocess
import sys

import pytest
import torch

from edgpu.energy import cross_term_clouds, energy_scores_clouds, reference_scores


def test_simulated_kernel():
    pytest.importorskip("numba")
    script = '''
import numpy as np
from edgpu.fused import _distance_mean
rng = np.random.default_rng(42)
for threads in (128, 256):
 for length, width in ((3, 5), (1, 1), (7, 1)):
  x = rng.normal(size=(2, length, 9)).astype(np.float32)
  y = rng.normal(size=(3, width, 9)).astype(np.float32)
  y[0, 0] = x[0, 0]  # repeated/zero-distance vector
  y[2, 0] = x[0, 0] + np.float32(1e-4)  # near cancellation
  xm = rng.random((2, length)) > .3
  ym = rng.random((3, width)) > .3
  xm[0, 0] = ym[0, 0] = True
  xm[1] = False  # empty mask gives zero cross term
  xf, yf = x.reshape(-1, 9), y.reshape(-1, 9)
  dots = xf @ yf.T
  saved = dots.copy()
  xs, ys = (xf*xf).sum(1), (yf*yf).sum(1)
  xc, yc = np.maximum(xm.sum(1), 1), np.maximum(ym.sum(1), 1)
  expected = np.zeros((2, 3), np.float32)
  for b in range(2):
   for c in range(3):
    dist = np.sqrt(np.maximum(-2*dots[b*length:(b+1)*length, c*width:(c+1)*width] + xs[b*length:(b+1)*length,None] + ys[None,c*width:(c+1)*width], 0))
    expected[b,c] = (dist*xm[b,:,None]*ym[c,None,:]).sum()/(xc[b]*yc[c])
  out = np.empty((2,3), np.float32)
  _distance_mean[(3,2),threads](dots,xs,ys,xm,ym,xc,yc,out)
  np.testing.assert_allclose(out, expected, atol=2e-6, rtol=2e-6)
  np.testing.assert_array_equal(dots, saved)
'''
    env = dict(os.environ, NUMBA_ENABLE_CUDASIM="1")
    subprocess.run([sys.executable, "-c", script], env=env, check=True, timeout=90)


def test_unknown_backend():
    x = torch.ones(1, 1, 3)
    mask = torch.ones(1, 1, dtype=torch.bool)
    with pytest.raises(ValueError, match="unknown cloud backend"):
        energy_scores_clouds(x, mask, x, mask, cloud_backend="invalid")


def test_cpu_rejected():
    pytest.importorskip("numba")
    from edgpu.fused import cross_term_clouds_fused
    x = torch.ones(1, 1, 3)
    with pytest.raises(ValueError, match="CUDA"):
        cross_term_clouds_fused(x, torch.ones(1, 1, dtype=torch.bool), x, torch.ones(1, 1, dtype=torch.bool))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires real CUDA GPU")
@pytest.mark.parametrize("threads", [128, 256])
def test_cuda_cross_term_and_stream(threads):
    pytest.importorskip("numba")
    from edgpu.fused import cross_term_clouds_fused
    torch.manual_seed(42)
    # Run on a non-default stream to exercise producer/consumer ordering.
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x, y = torch.randn(2, 7, 11, device="cuda"), torch.randn(3, 5, 11, device="cuda")
        y[0, 0] = x[0, 0]
        y[2, 0] = x[0, 0] + 1e-4
        xm = torch.arange(7, device="cuda")[None, :] < torch.tensor([7, 3], device="cuda")[:, None]
        ym = torch.arange(5, device="cuda")[None, :] < torch.tensor([5, 1, 4], device="cuda")[:, None]
        got = cross_term_clouds_fused(x, xm, y, ym, threads=threads)
        baseline = cross_term_clouds(x, xm, y, ym)
        scores = energy_scores_clouds(x, xm, y, ym, cloud_backend="numba")
    stream.synchronize()
    torch.testing.assert_close(got, baseline, atol=1e-4, rtol=1e-5)
    ref = reference_scores([a[m].cpu() for a, m in zip(x, xm)], [a[m].cpu() for a, m in zip(y, ym)])
    torch.testing.assert_close(scores.double().cpu(), ref, atol=1e-4, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires real CUDA GPU")
def test_cuda_retrieval_chunking():
    pytest.importorskip("numba")
    from edgpu.encode import QueryCloud
    from edgpu.retrieve import retrieve
    torch.manual_seed(17)
    qlens, dlens = torch.tensor([1, 3, 7]), torch.tensor([5, 1, 3, 8, 2])
    queries = QueryCloud(torch.randn(int(qlens.sum()), 11), qlens)
    docs = QueryCloud(torch.randn(int(dlens.sum()), 11), dlens)
    ref_s, ref_i = retrieve("ed-cloud", queries, docs, k=5, device="cuda")
    for batch, budget in ((1, 1e-5), (3, 1.0)):
        got_s, got_i = retrieve("ed-cloud", queries, docs, k=5, device="cuda",
                               batch_queries=batch, budget_gb=budget, cloud_backend="numba")
        assert torch.equal(got_i, ref_i)
        torch.testing.assert_close(got_s, ref_s, atol=1e-4, rtol=1e-5)
