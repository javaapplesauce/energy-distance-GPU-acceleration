from __future__ import annotations

import torch
from torch import Tensor


def cloud_svd(x: Tensor, k: int, centre: bool) -> tuple[Tensor, Tensor]:
    x = x.double()
    if centre:
        x = x - x.mean(0)
    _, s, vh = torch.linalg.svd(x, full_matrices=False)
    values, vectors = x.new_zeros(k), x.new_zeros(k, x.shape[1])
    m = min(k, len(s))
    values[:m], vectors[:m] = s[:m], vh[:m]
    return values, vectors


def align_signs(vectors: Tensor) -> Tensor:
    out = vectors.clone()
    for j in range(vectors.shape[1]):
        v = vectors[:, j]
        ref = torch.linalg.svd(v, full_matrices=False).Vh[0]
        if (v @ ref).sum() < 0:
            ref = -ref
        flip = (v @ ref) < 0
        out[flip, j] = -v[flip]
    return out


def query_svd(clouds: list[Tensor], k_values: int = 5, k_vectors: int = 2, centre: bool = False) -> dict[str, Tensor]:
    values, vectors = [], []
    for x in clouds:
        s, v = cloud_svd(x, max(k_values, k_vectors), centre)
        values.append(s[:k_values])
        vectors.append(v[:k_vectors])
    return {"values": torch.stack(values), "vectors": align_signs(torch.stack(vectors)).float()}
