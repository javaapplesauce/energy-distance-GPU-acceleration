"""Energy distance between a multi-vector query and single-vector documents.

For a query with token vectors x_1..x_n and a document vector y:

    A = (1/n)   * sum_i   ||x_i - y||        cross term
    B = (1/n^2) * sum_i,k ||x_i - x_k||      query self term
    D^2 = 2A - B                             (the document self term is 0: one point)

The retrieval score is -D^2, so higher means more similar. This is the quantity the
prior work computes (gnatesan/mteb-evaluator, ``energy_distance`` + ``ed_calc``).

B depends only on the query, so it shifts every document's score for that query by the
same amount and never changes a ranking. It is kept so scores are true -D^2 values.
"""

from __future__ import annotations

import torch
from torch import Tensor


def reference_scores(clouds: list[Tensor], docs: Tensor) -> Tensor:
    """Answer key: the formula written out literally, one (query, document) pair at a time.

    Float64, explicit differences, no masking or batching tricks. Slow by design.
    ``clouds[q]`` is [n_q, d]; ``docs`` is [N, d]. Returns [Q, N] float64 scores.
    """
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
    """B for a padded batch. ``x`` [B, L, d], ``mask`` [B, L] bool. Returns [B] float64.

    Done in float64 with the diagonal set to exactly zero: going through the Gram matrix
    in float32 leaves up to ~1e-4 of round-off in a squared self-distance, which the
    square root turns into as much as ~1e-2.
    """
    x = x.double()
    sq = (x * x).sum(-1)
    d2 = sq[:, :, None] + sq[:, None, :] - 2 * (x @ x.transpose(1, 2))
    d2.diagonal(dim1=1, dim2=2).zero_()
    dist = d2.clamp_min_(0).sqrt_()
    pair = (mask[:, :, None] & mask[:, None, :]).double()
    n = mask.sum(1).clamp_min(1).double()
    return (dist * pair).sum((1, 2)) / (n * n)


def cross_term(x: Tensor, mask: Tensor, docs: Tensor, docs_sq: Tensor | None = None) -> Tensor:
    """A for every (query, document) pair. ``x`` [B, L, d], ``docs`` [C, d]. Returns [B, C].

    ||x - y||^2 = ||x||^2 + ||y||^2 - 2 x.y, so all B*L*C distances come from one matrix
    multiplication followed by in-place add / clamp / sqrt on the [B*L, C] result. The
    masked mean over tokens is a second, small batched matmul.
    """
    b, l, d = x.shape
    flat = x.reshape(b * l, d)
    x_sq = (flat * flat).sum(1)
    if docs_sq is None:
        docs_sq = (docs * docs).sum(1)
    dist = flat @ docs.T
    dist.mul_(-2).add_(x_sq[:, None]).add_(docs_sq[None, :]).clamp_min_(0).sqrt_()
    weights = mask.to(x.dtype)
    weights = weights / weights.sum(1, keepdim=True).clamp_min(1)  # 1/n on real tokens, 0 on padding
    return torch.bmm(weights[:, None, :], dist.view(b, l, -1)).squeeze(1)


def energy_scores(x: Tensor, mask: Tensor, docs: Tensor, docs_sq: Tensor | None = None,
                  self_term: Tensor | None = None) -> Tensor:
    """-D^2 for a padded query batch against a document chunk. Runs on CPU or CUDA."""
    if self_term is None:
        self_term = query_self_term(x, mask)
    return self_term.to(x.dtype)[:, None] - 2 * cross_term(x, mask, docs, docs_sq)


def pooled(x: Tensor, mask: Tensor) -> Tensor:
    """Mean of the real tokens: the single-vector query used by cosine. [B, L, d] -> [B, d]."""
    w = mask.to(x.dtype)
    return (x * w[:, :, None]).sum(1) / w.sum(1, keepdim=True).clamp_min(1)


def centre_scores(q: Tensor, docs: Tensor, docs_sq: Tensor | None = None) -> Tensor:
    """Negated distance from the pooled query [B, d] to documents [C, d]. Returns [B, C].

    What energy distance becomes when a query's tokens are replaced by their centre. It
    isolates "distance instead of angle" from "all tokens instead of their mean".
    """
    if docs_sq is None:
        docs_sq = (docs * docs).sum(1)
    dist = q @ docs.T
    dist.mul_(-2).add_((q * q).sum(1)[:, None]).add_(docs_sq[None, :]).clamp_min_(0).sqrt_()
    return dist.neg_()


def cosine_scores(q: Tensor, docs: Tensor) -> Tensor:
    """Cosine similarity of pooled queries [B, d] and documents [C, d]. Returns [B, C]."""
    q = torch.nn.functional.normalize(q, dim=-1)
    docs = torch.nn.functional.normalize(docs, dim=-1)
    return q @ docs.T
