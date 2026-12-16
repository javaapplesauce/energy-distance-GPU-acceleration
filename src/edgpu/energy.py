"""Energy distance between a multi-vector query and single-vector documents.

For a query with token vectors x_1..x_n and a document vector y:

    A = (1/n)   * sum_i   ||x_i - y||        cross term
    B = (1/n^2) * sum_i,k ||x_i - x_k||      query self term
    D^2 = 2A - B                             (the document self term is 0: one point)

The retrieval score is -D^2, so higher means more similar. This is the quantity the
prior work computes (gnatesan/mteb-evaluator, ``energy_distance`` + ``ed_calc``).

B depends only on the query, so it shifts every document's score for that query by the
same amount and never changes a ranking. It is kept so scores are true -D^2 values.

Documents can also be kept as clouds (``*_clouds`` functions, similarity name "ed-cloud").
For document token vectors y_1..y_m the full energy distance between the two clouds is

    A = (1/nm)  * sum_i,j ||x_i - y_j||      cross term
    C = (1/m^2) * sum_j,l ||y_j - y_l||      document self term
    D^2 = 2A - B - C

C differs from document to document, so unlike B it does change the ranking. Self terms
average over all n^2 (or m^2) ordered pairs, zero diagonal included, as the prior work's
``ed_calc`` does; with that convention D^2 >= 0, and a one-token document gives C = 0 and
the single-vector formula above.
"""

from __future__ import annotations

import torch
from torch import Tensor


def _mean_distance(a: Tensor, b: Tensor) -> Tensor:
    """Mean of ||a_i - b_j|| over every pair of rows, from explicit differences."""
    return torch.linalg.vector_norm(a[:, None, :] - b[None, :, :], dim=-1).mean()


def reference_scores(clouds: list[Tensor], docs: Tensor | list[Tensor]) -> Tensor:
    """Answer key: the formula written out literally, one (query, document) pair at a time.

    Float64, explicit differences, no masking or batching tricks. Slow by design.
    ``clouds[q]`` is [n_q, d]. ``docs`` is [N, d] for single-vector documents, or a list of
    [m_j, d] clouds. Returns [Q, N] float64 scores.
    """
    if isinstance(docs, Tensor):
        docs = list(docs[:, None, :])  # one-point clouds: their self term is exactly 0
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
    """Mean distance between two tokens of the same cloud, for a padded batch of clouds.

    ``x`` [B, L, d], ``mask`` [B, L] bool. Returns [B] float64. This is B for queries and C
    for documents kept as clouds.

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


query_self_term = self_term


def _mean_weights(mask: Tensor, dtype: torch.dtype) -> Tensor:
    """Per-token weights that turn a sum into a masked mean: 1/n on real tokens, 0 on padding."""
    weights = mask.to(dtype)
    return weights / weights.sum(1, keepdim=True).clamp_min(1)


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
    return torch.bmm(_mean_weights(mask, x.dtype)[:, None, :], dist.view(b, l, -1)).squeeze(1)


def cross_term_clouds(x: Tensor, mask: Tensor, y: Tensor, y_mask: Tensor, y_sq: Tensor | None = None) -> Tensor:
    """A for every (query, document) pair when documents are clouds too.

    ``x`` [B, L, d], ``y`` [C, M, d] with ``y_mask`` [C, M]; ``y_sq`` [C*M] if given.
    Returns [B, C]. The same single matrix multiplication as ``cross_term``, with every
    document token as a column: the [B*L, C*M] distance table is averaged over the query's
    tokens (a small batched matmul) and then over each document's tokens.
    """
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
    """-D^2 for a padded query batch against a document chunk. Runs on CPU or CUDA."""
    if self_term is None:
        self_term = query_self_term(x, mask)
    return self_term.to(x.dtype)[:, None] - 2 * cross_term(x, mask, docs, docs_sq)


def energy_scores_clouds(x: Tensor, mask: Tensor, y: Tensor, y_mask: Tensor, y_sq: Tensor | None = None,
                         x_self: Tensor | None = None, y_self: Tensor | None = None,
                         *, cloud_backend: str = "torch") -> Tensor:
    """-D^2 between padded query clouds and padded document clouds. Returns [B, C]."""
    if cloud_backend not in ("torch", "numba"):
        raise ValueError(f"unknown cloud backend: {cloud_backend}")
    if x_self is None:
        x_self = self_term(x, mask)
    if y_self is None:
        y_self = self_term(y, y_mask)
    if cloud_backend == "numba":
        from .fused import cross_term_clouds_fused
        cross = cross_term_clouds_fused(x, mask, y, y_mask, y_sq)
    else:
        cross = cross_term_clouds(x, mask, y, y_mask, y_sq)
    return x_self.to(x.dtype)[:, None] + y_self.to(x.dtype)[None, :] - 2 * cross


def training_scores_clouds(x: Tensor, mask: Tensor, y: Tensor, y_mask: Tensor) -> Tensor:
    """C - 2A for a training batch, differentiable. ``x`` [B, L, d], ``y`` [C, M, d]. Returns [B, C].

    This is -D^2 without the query self term B: B is the same for every document in a row
    and cross-entropy ignores a constant added to a row. The document self term C differs
    per column and must stay. No in-place operations, and the square root is kept away from
    zero (its gradient there is infinite): squared distances are clamped at 1e-12, and the
    distance of a document token to itself is set to exactly 0 after the square root, which
    also stops any gradient through it.
    """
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
