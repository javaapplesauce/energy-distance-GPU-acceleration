from __future__ import annotations

import torch
from torch import Tensor


def reference_scores(clouds: list[Tensor], docs: Tensor) -> Tensor:
    docs = docs.double().cpu()
    out = torch.empty(len(clouds), docs.shape[0], dtype=torch.float64)
    for q, x in enumerate(clouds):
        x = x.double().cpu()
        self_term = torch.linalg.vector_norm(x[:, None, :] - x[None, :, :], dim=-1).mean()
        for j in range(docs.shape[0]):
            cross = torch.linalg.vector_norm(x - docs[j], dim=-1).mean()
            out[q, j] = -(2 * cross - self_term)
    return out


def query_self_term(x: Tensor, mask: Tensor) -> Tensor:
    x = x.double()
    sq = (x * x).sum(-1)
    d2 = sq[:, :, None] + sq[:, None, :] - 2 * (x @ x.transpose(1, 2))
    d2.diagonal(dim1=1, dim2=2).zero_()
    dist = d2.clamp_min_(0).sqrt_()
    pair = (mask[:, :, None] & mask[:, None, :]).double()
    n = mask.sum(1).clamp_min(1).double()
    return (dist * pair).sum((1, 2)) / (n * n)


def cross_term(x: Tensor, mask: Tensor, docs: Tensor, docs_sq: Tensor | None = None) -> Tensor:
    b, l, d = x.shape
    flat = x.reshape(b * l, d)
    x_sq = (flat * flat).sum(1)
    if docs_sq is None:
        docs_sq = (docs * docs).sum(1)
    dist = flat @ docs.T
    dist.mul_(-2).add_(x_sq[:, None]).add_(docs_sq[None, :]).clamp_min_(0).sqrt_()
    weights = mask.to(x.dtype)
    weights = weights / weights.sum(1, keepdim=True).clamp_min(1)
    return torch.bmm(weights[:, None, :], dist.view(b, l, -1)).squeeze(1)


def energy_scores(x: Tensor, mask: Tensor, docs: Tensor, docs_sq: Tensor | None = None,
                  self_term: Tensor | None = None) -> Tensor:
    if self_term is None:
        self_term = query_self_term(x, mask)
    return self_term.to(x.dtype)[:, None] - 2 * cross_term(x, mask, docs, docs_sq)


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
