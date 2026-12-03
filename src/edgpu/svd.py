"""Singular value decomposition of query token clouds, as features for predicting whether
energy distance or cosine retrieves better for a query.

A query with n tokens is an [n, d] matrix X. Its SVD X = U S V^T gives singular values
s_1 >= s_2 >= ... (how far the cloud extends along each main direction) and right singular
vectors v_1, v_2, ... (those directions, each of length d). U has one row per token, so its
size changes from query to query and it is not used as a feature.

Two variants:

- uncentred: the SVD of X itself. v_1 is close to the direction of the mean token vector,
  which is all that cosine sees.
- centred: the SVD of X minus its mean token, the principal components of the cloud. This
  describes the spread around the mean, which energy distance sees and cosine does not.

Singular vectors have no fixed sign (v and -v are equally valid), so ``align_signs`` flips
them to agree with a reference direction shared by all queries.
"""

from __future__ import annotations

import torch
from torch import Tensor


def cloud_svd(x: Tensor, k: int, centre: bool) -> tuple[Tensor, Tensor]:
    """Top-``k`` singular values [k] and right singular vectors [k, d] of one cloud [n, d].

    Float64. A cloud with fewer than ``k`` directions is padded with zero values and vectors.
    """
    x = x.double()
    if centre:
        x = x - x.mean(0)
    _, s, vh = torch.linalg.svd(x, full_matrices=False)
    values, vectors = x.new_zeros(k), x.new_zeros(k, x.shape[1])
    m = min(k, len(s))
    values[:m], vectors[:m] = s[:m], vh[:m]
    return values, vectors


def align_signs(vectors: Tensor) -> Tensor:
    """Flip singular vectors so they point the same way across queries.

    ``vectors`` is [Q, k, d]. For each rank j, the reference is the direction that the
    queries' j-th vectors agree with most (the top singular vector of the [Q, d] matrix of
    them, which is unaffected by their signs). Each vector is flipped if it points away
    from it. A fixed rule such as "agree with the mean token" fails for v_2, which is
    nearly perpendicular to the mean.
    """
    out = vectors.clone()
    for j in range(vectors.shape[1]):
        v = vectors[:, j]
        ref = torch.linalg.svd(v, full_matrices=False).Vh[0]
        if (v @ ref).sum() < 0:  # orient the reference itself deterministically
            ref = -ref
        flip = (v @ ref) < 0
        out[flip, j] = -v[flip]
    return out


def query_svd(clouds: list[Tensor], k_values: int = 5, k_vectors: int = 2, centre: bool = False) -> dict[str, Tensor]:
    """SVD features for every query.

    Returns ``values`` [Q, k_values] float64 (raw singular values, not divided by length)
    and ``vectors`` [Q, k_vectors, d] float32 with aligned signs.
    """
    values, vectors = [], []
    for x in clouds:
        s, v = cloud_svd(x, max(k_values, k_vectors), centre)
        values.append(s[:k_values])
        vectors.append(v[:k_vectors])
    return {"values": torch.stack(values), "vectors": align_signs(torch.stack(vectors)).float()}
