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
        query_self = _mean_distance(x, x)
        for j, y in enumerate(docs):
            out[q, j] = -(2 * _mean_distance(x, y) - query_self - doc_self[j])
    return out


def self_term(x: Tensor, mask: Tensor) -> Tensor:
    x = x.double()
    sq = (x * x).sum(-1)
    d2 = sq[:, :, None] + sq[:, None, :] - 2 * (x @ x.transpose(1, 2))
    d2.diagonal(dim1=1, dim2=2).zero_()
    dist = d2.clamp_min_(0).sqrt_()
    pair = (mask[:, :, None] & mask[:, None, :]).double()
    n = mask.sum(1).clamp_min(1).double()
    return (dist * pair).sum((1, 2)) / (n * n)


query_self_term = self_term


def _mean_weights(mask: Tensor, dtype: torch.dtype) -> Tensor:
    weights = mask.to(dtype)
    return weights / weights.sum(1, keepdim=True).clamp_min(1)


def cross_term(x: Tensor, mask: Tensor, docs: Tensor, docs_sq: Tensor | None = None) -> Tensor:
    b, l, d = x.shape
    flat = x.reshape(b * l, d)
    x_sq = (flat * flat).sum(1)
    if docs_sq is None:
        docs_sq = (docs * docs).sum(1)
    dist = flat @ docs.T
    dist.mul_(-2).add_(x_sq[:, None]).add_(docs_sq[None, :]).clamp_min_(0).sqrt_()
    return torch.bmm(_mean_weights(mask, x.dtype)[:, None, :], dist.view(b, l, -1)).squeeze(1)


def cross_term_clouds(x: Tensor, mask: Tensor, y: Tensor, y_mask: Tensor, y_sq: Tensor | None = None) -> Tensor:
    b, l, d = x.shape
    c, m, _ = y.shape
    flat_x, flat_y = x.reshape(b * l, d), y.reshape(c * m, d)
    x_sq = (flat_x * flat_x).sum(1)
    if y_sq is None:
        y_sq = (flat_y * flat_y).sum(1)
    dist = flat_x @ flat_y.T
    dist.mul_(-2).add_(x_sq[:, None]).add_(y_sq[None, :]).clamp_min_(0).sqrt_()
    per_doc_token = torch.bmm(_mean_weights(mask, x.dtype)[:, None, :], dist.view(b, l, c * m)).squeeze(1)
    return (per_doc_token.view(b, c, m) * _mean_weights(y_mask, x.dtype)).sum(2)


def energy_scores(x: Tensor, mask: Tensor, docs: Tensor, docs_sq: Tensor | None = None,
                  self_term: Tensor | None = None) -> Tensor:
    if self_term is None:
        self_term = query_self_term(x, mask)
    return self_term.to(x.dtype)[:, None] - 2 * cross_term(x, mask, docs, docs_sq)


def energy_scores_clouds(x: Tensor, mask: Tensor, y: Tensor, y_mask: Tensor, y_sq: Tensor | None = None,
                         x_self: Tensor | None = None, y_self: Tensor | None = None) -> Tensor:
    if x_self is None:
        x_self = self_term(x, mask)
    if y_self is None:
        y_self = self_term(y, y_mask)
    cross = cross_term_clouds(x, mask, y, y_mask, y_sq)
    return x_self.to(x.dtype)[:, None] + y_self.to(x.dtype)[None, :] - 2 * cross


def training_scores_clouds(x: Tensor, mask: Tensor, y: Tensor, y_mask: Tensor) -> Tensor:
    b, l, d = x.shape
    c, m, _ = y.shape
    flat_x, flat_y = x.reshape(b * l, d), y.reshape(c * m, d)
    y_sq = (y * y).sum(-1)
    d2 = (flat_x * flat_x).sum(1)[:, None] + y_sq.reshape(-1)[None, :] - 2 * flat_x @ flat_y.T
    dist = d2.clamp_min(1e-12).sqrt().view(b, l, c, m)
    w_x, w_y = _mean_weights(mask, x.dtype), _mean_weights(y_mask, x.dtype)
    cross = torch.einsum("bl,blcm,cm->bc", w_x, dist, w_y)

    d2 = y_sq[:, :, None] + y_sq[:, None, :] - 2 * y @ y.transpose(1, 2)
    same_token = torch.eye(m, dtype=torch.bool, device=y.device)
    dist = d2.clamp_min(1e-12).sqrt().masked_fill(same_token, 0.0)
    doc_self = torch.einsum("cm,cmn,cn->c", w_y, dist, w_y)
    return doc_self[None, :] - 2 * cross


def pooled(x: Tensor, mask: Tensor) -> Tensor:
    w = mask.to(x.dtype)
    return (x * w[:, :, None]).sum(1) / w.sum(1, keepdim=True).clamp_min(1)


def centre_scores(q: Tensor, docs: Tensor, docs_sq: Tensor | None = None) -> Tensor:
    if docs_sq is None:
        docs_sq = (docs * docs).sum(1)
    dist = q @ docs.T
    dist.mul_(-2).add_((q * q).sum(1)[:, None]).add_(docs_sq[None, :]).clamp_min_(0).sqrt_()
    return dist.neg_()


def cosine_scores(q: Tensor, docs: Tensor) -> Tensor:
    q = torch.nn.functional.normalize(q, dim=-1)
    docs = torch.nn.functional.normalize(docs, dim=-1)
    return q @ docs.T
