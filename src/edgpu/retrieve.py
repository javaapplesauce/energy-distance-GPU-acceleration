"""Score every query against every document and keep each query's top-k.

Queries are grouped into length-sorted batches (so little padding is computed) and the
corpus is processed in chunks sized from a memory budget. The top-k is kept on the scoring
device and merged chunk by chunk, so the full [Q, N] score table never exists.

With ``sim="ed-cloud"`` the documents are token clouds as well. They are sorted by length
too, and a chunk is a number of document tokens instead of a number of documents.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .encode import DocCloud, QueryCloud
from .energy import (cosine_scores, energy_scores, energy_scores_clouds, pooled, reference_scores,
                     self_term)
from .timing import Stopwatch


def _doc_chunk(n_rows: int, dim: int, budget_gb: float, itemsize: int) -> int:
    # Two things must fit in the budget. The [rows, chunk] score table: 2.5x covers it and
    # the matmul's own output (measured peak was 2.1x on a 2080 Ti). And the chunk's own
    # vectors: 3x covers them, the temporary for their squared lengths, and cosine's
    # normalised copy. Cosine has few rows, so without the second limit its chunk would be
    # millions of documents and the vectors alone would overflow the GPU.
    budget = budget_gb * 2**30
    return max(1, int(min(budget / (n_rows * itemsize * 2.5), budget / (dim * itemsize * 3))))


def _query_batches(sim: str, queries: QueryCloud, batch_queries: int, device: torch.device,
                   dtype: torch.dtype) -> list[tuple]:
    """Length-sorted query batches on the device: (query indices, vectors, mask, self term)."""
    order = torch.argsort(queries.lengths, descending=True, stable=True)
    batches = []
    for i in range(0, len(queries), batch_queries):
        idx = order[i : i + batch_queries]
        x, mask = queries.padded(idx)
        x, mask, idx = x.to(device, dtype), mask.to(device), idx.to(device)
        if sim == "cos":
            batches.append((idx, pooled(x, mask), None, None))
        else:
            batches.append((idx, x, mask, self_term(x, mask)))
    return batches


def _keep_best(best_s: Tensor, best_i: Tensor, idx: Tensor, scores: Tensor, doc_index: Tensor | int, k: int) -> None:
    """Merge one chunk's scores into the running top-k of the queries in ``idx``.

    ``doc_index`` maps a column of ``scores`` to a document: an offset, or one index per column.
    """
    top_s, top_i = torch.topk(scores, min(k, scores.shape[1]), dim=1)
    top_i = top_i + doc_index if isinstance(doc_index, int) else doc_index[top_i]
    merged_s = torch.cat([best_s[idx], top_s], dim=1)
    merged_i = torch.cat([best_i[idx], top_i], dim=1)
    keep_s, keep = torch.topk(merged_s, k, dim=1)
    best_s[idx], best_i[idx] = keep_s, merged_i.gather(1, keep)


def _doc_cloud_chunks(lengths: Tensor, tokens: int) -> list[Tensor]:
    """Document indices, longest first, cut so each chunk pads to at most ``tokens`` tokens."""
    order = torch.argsort(lengths, descending=True, stable=True)
    chunks, i = [], 0
    while i < len(order):
        n = max(1, tokens // max(1, int(lengths[order[i]])))  # the first document is the longest left
        chunks.append(order[i : i + n])
        i += n
    return chunks


def _self_terms(y: Tensor, mask: Tensor, max_tokens: int = 2**15) -> Tensor:
    """``self_term`` for a large padded batch, a slice at a time so its float64 copies stay small."""
    step = max(1, max_tokens // y.shape[1])
    return torch.cat([self_term(y[i : i + step], mask[i : i + step]) for i in range(0, len(y), step)])


@torch.inference_mode()
def retrieve(sim: str, queries: QueryCloud, docs: Tensor | DocCloud, k: int = 1000,
             device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32,
             batch_queries: int = 128, budget_gb: float = 4.0,
             timings: dict | None = None) -> tuple[Tensor, Tensor]:
    """Top-k documents per query. ``sim`` is "ed", "cos" or "ed-cloud".

    ``docs`` is [N, d] pooled vectors for "ed" and "cos", and a ``DocCloud`` for "ed-cloud".
    Returns (scores [Q, k], doc indices [Q, k]) on the CPU, rows in query order, best first.
    If ``timings`` is given it receives ``prepare_s`` (batching queries, moving them to the
    device, query self term) and ``score_s`` (scoring every chunk and merging the top-k;
    for "ed-cloud" this includes the document self terms).
    """
    device = torch.device(device)
    cloud_docs = sim == "ed-cloud"
    n_q, n_docs = len(queries), len(docs) if cloud_docs else docs.shape[0]
    dim = docs.flat.shape[1] if cloud_docs else docs.shape[1]
    k = min(k, n_docs)
    clock = Stopwatch(device)

    batches = _query_batches(sim, queries, batch_queries, device, dtype)
    rows = max(b[1].shape[0] * (b[1].shape[1] if sim != "cos" else 1) for b in batches)
    # Columns of the score table per chunk: documents, or document tokens for "ed-cloud".
    chunk = _doc_chunk(rows, dim, budget_gb, torch.finfo(dtype).bits // 8)
    prepare_s = clock.lap()

    best_s = torch.full((n_q, k), -torch.inf, device=device, dtype=dtype)
    best_i = torch.zeros((n_q, k), device=device, dtype=torch.long)
    if cloud_docs:
        for doc_idx in _doc_cloud_chunks(docs.lengths, chunk):
            y, y_mask = docs.padded(doc_idx)
            y, y_mask, doc_idx = y.to(device, dtype), y_mask.to(device), doc_idx.to(device)
            y_self = _self_terms(y, y_mask)
            y_sq = (y * y).sum(-1).reshape(-1)
            for idx, x, mask, x_self in batches:
                s = energy_scores_clouds(x, mask, y, y_mask, y_sq, x_self, y_self)
                _keep_best(best_s, best_i, idx, s, doc_idx, k)
    else:
        chunk = min(n_docs, chunk)
        for start in range(0, n_docs, chunk):
            y = docs[start : start + chunk].to(device, dtype)
            y_sq = (y * y).sum(1)
            for idx, x, mask, x_self in batches:
                s = energy_scores(x, mask, y, y_sq, x_self) if sim == "ed" else cosine_scores(x, y)
                _keep_best(best_s, best_i, idx, s, start, k)
    best_s, best_i = best_s.cpu(), best_i.cpu()
    if timings is not None:
        timings.update(prepare_s=prepare_s, score_s=clock.lap())
    return best_s, best_i


def retrieve_reference(sim: str, queries: QueryCloud, docs: Tensor | DocCloud,
                       k: int = 1000) -> tuple[Tensor, Tensor]:
    """Same output as ``retrieve`` from the literal float64 formulas and a full sort."""
    if sim == "ed-cloud":
        scores = reference_scores(queries.clouds(), docs.clouds())
    elif sim == "ed":
        scores = reference_scores(queries.clouds(), docs)
    else:
        q = torch.stack([c.double().mean(0) for c in queries.clouds()])
        scores = cosine_scores(q, docs.double())
    top_s, top_i = torch.sort(scores, dim=1, descending=True, stable=True)
    k = min(k, scores.shape[1])
    return top_s[:, :k], top_i[:, :k]


def to_run(scores: Tensor, indices: Tensor, query_ids: list[str], doc_ids: list[str]) -> dict[str, dict[str, float]]:
    """pytrec_eval run: {query id: {doc id: score}}.

    A document with the query's own id is dropped, as BEIR does: in datasets such as ArguAna
    the query is itself a corpus entry and would otherwise always rank first.
    """
    scores, indices = scores.tolist(), indices.tolist()
    return {q: {doc_ids[j]: s for j, s in zip(indices[r], scores[r]) if doc_ids[j] != q}
            for r, q in enumerate(query_ids)}
