"""Inference-only, IO-aware post-GEMM fusion for document-cloud ED.

The dot-product matrix remains materialized. Requires optional ``fused`` dependencies
and a CUDA GPU; the normal PyTorch backend never imports this module.
"""
import math

import torch
from numba import cuda, float32


@cuda.jit(fastmath=False)
def _distance_mean(dots, x_sq, y_sq, x_mask, y_mask, x_count, y_count, out):
    doc, query = cuda.blockIdx.x, cuda.blockIdx.y
    tid = cuda.threadIdx.x
    length, width = x_mask.shape[1], y_mask.shape[1]
    partial = cuda.shared.array(256, float32)
    total = float32(0)
    for pair in range(tid, length * width, cuda.blockDim.x):
        i, j = pair // width, pair % width
        if x_mask[query, i] and y_mask[doc, j]:
            distance = float32(-2) * dots[query * length + i, doc * width + j]
            distance = distance + x_sq[query * length + i]
            distance = distance + y_sq[doc * width + j]
            if distance < 0:
                distance = float32(0)
            total += float32(math.sqrt(distance))
    partial[tid] = total
    cuda.syncthreads()
    step = cuda.blockDim.x // 2
    while step:
        if tid < step:
            partial[tid] += partial[tid + step]
        cuda.syncthreads()
        step //= 2
    if tid == 0:
        out[query, doc] = partial[0] / float32(x_count[query] * y_count[doc])


def reduce_cloud_distances(dots, x_sq, y_sq, x_mask, y_mask, *, threads=128):
    """Read [B*L,C*M] dot products once; return [B,C] masked mean distances.

    Does not mutate inputs. All inputs must be contiguous CUDA tensors on one device.
    Uses PyTorch's current CUDA stream, including when it is a non-default stream.
    The caller must establish normal PyTorch dependencies for cross-stream inputs.
    """
    if threads not in (128, 256):
        raise ValueError("threads must be 128 or 256")
    tensors = (dots, x_sq, y_sq, x_mask, y_mask)
    if not all(t.is_cuda and t.device == dots.device for t in tensors):
        raise ValueError("fused scoring requires all inputs on the same CUDA device")
    if any(t.requires_grad for t in tensors):
        raise ValueError("fused scoring is inference-only; detach inputs or use torch backend")
    if any(not t.is_contiguous() for t in tensors):
        raise ValueError("fused scoring requires contiguous inputs")
    if any(t.dtype != torch.float32 for t in tensors[:3]):
        raise ValueError("fused scoring requires float32 dot products and norms")
    if x_mask.dtype != torch.bool or y_mask.dtype != torch.bool or x_mask.ndim != 2 or y_mask.ndim != 2:
        raise ValueError("masks must be two-dimensional bool tensors")
    b, length = x_mask.shape
    c, width = y_mask.shape
    if min(b, length, c, width) < 1:
        raise ValueError("empty dimensions are unsupported")
    if dots.shape != (b * length, c * width) or x_sq.shape != (b * length,) or y_sq.shape != (c * width,):
        raise ValueError("dot-product/norm shapes do not match masks")
    counts_x = x_mask.sum(1).clamp_min(1)
    counts_y = y_mask.sum(1).clamp_min(1)
    out = torch.empty((b, c), device=dots.device, dtype=dots.dtype)
    with cuda.gpus[dots.device.index]:
        stream = cuda.external_stream(torch.cuda.current_stream(dots.device).cuda_stream)
        # No implicit synchronization: all producers and this launch use the same stream.
        arrays = [cuda.as_cuda_array(t, sync=False) for t in (*tensors, counts_x, counts_y, out)]
        _distance_mean[(c, b), threads, stream](*arrays)
    return out


def cross_term_clouds_fused(x, mask, y, y_mask, y_sq=None, *, threads=128):
    """Same FP32 matmul as the baseline followed by fused distance + masked means."""
    if x.ndim != 3 or y.ndim != 3 or x.shape[2] != y.shape[2]:
        raise ValueError("expected [B,L,d] and [C,M,d] inputs with matching dimensions")
    if not x.is_cuda or not y.is_cuda or x.dtype != torch.float32 or y.dtype != torch.float32:
        raise ValueError("fused scoring requires float32 CUDA clouds")
    if x.requires_grad or y.requires_grad:
        raise ValueError("fused scoring is inference-only")
    flat_x, flat_y = x.flatten(0, 1), y.flatten(0, 1)
    x_sq = (flat_x * flat_x).sum(1)
    if y_sq is None:
        y_sq = (flat_y * flat_y).sum(1)
    with torch.profiler.record_function("edgpu.cloud.matmul"):
        dots = flat_x @ flat_y.T
    with torch.profiler.record_function("edgpu.cloud.fused_reduce"):
        return reduce_cloud_distances(dots, x_sq, y_sq, mask, y_mask, threads=threads)
