import math

import torch
from numba import cuda, float32

THREADS = 128


@cuda.jit(fastmath=False)
def _distance_mean(dots, x_sq, y_sq, x_mask, y_mask, x_count, y_count, out):
    doc, query = cuda.blockIdx.x, cuda.blockIdx.y
    tid = cuda.threadIdx.x
    length, width = x_mask.shape[1], y_mask.shape[1]
    partial = cuda.shared.array(THREADS, float32)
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


def reduce_cloud_distances(dots, x_sq, y_sq, x_mask, y_mask):
    # one pass over the [B*L, C*M] dot products gives the [B, C] masked mean distances
    b, c = len(x_mask), len(y_mask)
    out = torch.empty((b, c), device=dots.device, dtype=dots.dtype)
    with cuda.gpus[dots.device.index]:
        stream = cuda.external_stream(torch.cuda.current_stream(dots.device).cuda_stream)
        arrays = [cuda.as_cuda_array(t, sync=False) for t in
                  (dots, x_sq, y_sq, x_mask, y_mask, x_mask.sum(1).clamp_min(1), y_mask.sum(1).clamp_min(1), out)]
        _distance_mean[(c, b), THREADS, stream](*arrays)
    return out


def cross_term_clouds_fused(x, mask, y, y_mask, y_sq=None):
    flat_x, flat_y = x.flatten(0, 1), y.flatten(0, 1)
    x_sq = (flat_x * flat_x).sum(1)
    if y_sq is None:
        y_sq = (flat_y * flat_y).sum(1)
    with torch.profiler.record_function("edgpu.cloud.matmul"):
        dots = flat_x @ flat_y.T
    with torch.profiler.record_function("edgpu.cloud.fused_reduce"):
        return reduce_cloud_distances(dots, x_sq, y_sq, mask, y_mask)
