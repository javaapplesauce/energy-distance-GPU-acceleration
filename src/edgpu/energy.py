"""Energy distance between token clouds, D^2 = 2A - B - C; the retrieval score is -D^2."""

from __future__ import annotations

import torch
from torch import Tensor


def _mean_distance(a: Tensor, b: Tensor) -> Tensor:
    return torch.linalg.vector_norm(a[:, None, :] - b[None, :, :], dim=-1).mean()


def reference_scores(clouds: list[Tensor], docs: Tensor | list[Tensor]) -> Tensor:
    if isinstance(docs, Tensor):
        docs = list(docs[:, None, :])
    docs = [y.double().cpu() for y in docs]
    doc_self = [_mean_distance(y, y) for y in docs]
    out = torch.empty(len(clouds), len(docs), dtype=torch.float64)
    for q, x in enumerate(clouds):
        x = x.double().cpu()
        x_self = _mean_distance(x, x)
        for j, y in enumerate(docs):
            out[q, j] = -(2 * _mean_distance(x, y) - x_self - doc_self[j])
    return out


def self_term(x: Tensor, mask: Tensor) -> Tensor:
    # float64 with an exact zero diagonal: float32 round-off in the Gram matrix grows to ~1e-2 after the sqrt
    x = x.double()
    sq = (x * x).sum(-1)
    d2 = sq[:, :, None] + sq[:, None, :] - 2 * (x @ x.transpose(1, 2))
    d2.diagonal(dim1=1, dim2=2).zero_()
    dist = d2.clamp_min_(0).sqrt_()
    pair = (mask[:, :, None] & mask[:, None, :]).double()
    n = mask.sum(1).clamp_min(1).double()
    return (dist * pair).sum((1, 2)) / (n * n)


def _mean_weights(mask: Tensor, dtype: torch.dtype) -> Tensor:
    weights = mask.to(dtype)
    return weights / weights.sum(1, keepdim=True).clamp_min(1)


def _distances(x: Tensor, y: Tensor, y_sq: Tensor | None = None) -> Tensor:
    if y_sq is None:
        y_sq = (y * y).sum(1)
    return (x @ y.T).mul_(-2).add_((x * x).sum(1)[:, None]).add_(y_sq[None, :]).clamp_min_(0).sqrt_()


def _query_mean(dist: Tensor, mask: Tensor) -> Tensor:
    b, l = mask.shape
    return torch.bmm(_mean_weights(mask, dist.dtype)[:, None, :], dist.view(b, l, -1)).squeeze(1)


def cross_term(x: Tensor, mask: Tensor, docs: Tensor, docs_sq: Tensor | None = None) -> Tensor:
    return _query_mean(_distances(x.flatten(0, 1), docs, docs_sq), mask)


def cross_term_clouds(x: Tensor, mask: Tensor, y: Tensor, y_mask: Tensor, y_sq: Tensor | None = None) -> Tensor:
    c, m, _ = y.shape
    per_token = _query_mean(_distances(x.flatten(0, 1), y.flatten(0, 1), y_sq), mask)
    return (per_token.view(-1, c, m) * _mean_weights(y_mask, x.dtype)).sum(2)


def energy_scores(x: Tensor, mask: Tensor, docs: Tensor, docs_sq: Tensor | None = None,
                  x_self: Tensor | None = None) -> Tensor:
    if x_self is None:
        x_self = self_term(x, mask)
    return x_self.to(x.dtype)[:, None] - 2 * cross_term(x, mask, docs, docs_sq)


def energy_scores_clouds(x: Tensor, mask: Tensor, y: Tensor, y_mask: Tensor, y_sq: Tensor | None = None,
                         x_self: Tensor | None = None, y_self: Tensor | None = None,
                         cloud_backend: str = "torch") -> Tensor:
    if x_self is None:
        x_self = self_term(x, mask)
    if y_self is None:
        y_self = self_term(y, y_mask)
    if cloud_backend == "numba":
        from .fused import cross_term_clouds_fused as cross
    else:
        cross = cross_term_clouds
    return x_self.to(x.dtype)[:, None] + y_self.to(x.dtype)[None, :] - 2 * cross(x, mask, y, y_mask, y_sq)


def training_scores_clouds(x: Tensor, mask: Tensor, y: Tensor, y_mask: Tensor) -> Tensor:
    # C - 2A: the query self term is constant per row, and the clamp keeps the sqrt gradient finite
    b, l, d = x.shape
    c, m, _ = y.shape
    flat_x, flat_y = x.reshape(b * l, d), y.reshape(c * m, d)
    y_sq = (y * y).sum(-1)
    d2 = (flat_x * flat_x).sum(1)[:, None] + y_sq.reshape(-1)[None, :] - 2 * flat_x @ flat_y.T
    dist = d2.clamp_min(1e-12).sqrt().view(b, l, c, m)
    w_x, w_y = _mean_weights(mask, x.dtype), _mean_weights(y_mask, x.dtype)
    cross = torch.einsum("bl,blcm,cm->bc", w_x, dist, w_y)

    d2 = y_sq[:, :, None] + y_sq[:, None, :] - 2 * y @ y.transpose(1, 2)
    dist = d2.clamp_min(1e-12).sqrt().masked_fill(torch.eye(m, dtype=torch.bool, device=y.device), 0.0)
    doc_self = torch.einsum("cm,cmn,cn->c", w_y, dist, w_y)
    return doc_self[None, :] - 2 * cross


def pooled(x: Tensor, mask: Tensor) -> Tensor:
    w = mask.to(x.dtype)
    return (x * w[:, :, None]).sum(1) / w.sum(1, keepdim=True).clamp_min(1)


def centre_scores(q: Tensor, docs: Tensor, docs_sq: Tensor | None = None) -> Tensor:
    return _distances(q, docs, docs_sq).neg_()


def cosine_scores(q: Tensor, docs: Tensor) -> Tensor:
    q = torch.nn.functional.normalize(q, dim=-1)
    docs = torch.nn.functional.normalize(docs, dim=-1)
    return q @ docs.T
