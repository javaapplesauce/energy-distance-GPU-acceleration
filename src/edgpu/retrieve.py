"""Score every query against every document and keep each query's top-k.

Queries are grouped into length-sorted batches (so little padding is computed) and the
corpus is processed in chunks sized from a memory budget. The top-k is kept on the scoring
device and merged chunk by chunk, so the full [Q, N] score table never exists.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .encode import QueryCloud
from .energy import centre_scores, cosine_scores, energy_scores, pooled, query_self_term, reference_scores
from .timing import Stopwatch


def _doc_chunk(n_rows: int, dim: int, budget_gb: float, itemsize: int) -> int:
    # Two things must fit in the budget. The [rows, chunk] score table: 2.5x covers it and
    # the matmul's own output (measured peak was 2.1x on a 2080 Ti). And the chunk's own
    # vectors: 3x covers them, the temporary for their squared lengths, and cosine's
    # normalised copy. Cosine has few rows, so without the second limit its chunk would be
    # millions of documents and the vectors alone would overflow the GPU.
    budget = budget_gb * 2**30
    return max(1, int(min(budget / (n_rows * itemsize * 2.5), budget / (dim * itemsize * 3))))


def _query_batches(sim: str, queries: QueryCloud, device: torch.device, dtype: torch.dtype,
                   batch_queries: int) -> list[tuple]:
    """Length-sorted query batches on the device: (query rows, vectors, mask, self term)."""
    order = torch.argsort(queries.lengths, descending=True, stable=True)
    batches = []
    for i in range(0, len(queries), batch_queries):
        idx = order[i : i + batch_queries]
        x, mask = queries.padded(idx)
        x, mask, idx = x.to(device, dtype), mask.to(device), idx.to(device)
        if sim == "ed":
            batches.append((idx, x, mask, query_self_term(x, mask)))
        else:
            batches.append((idx, pooled(x, mask), None, None))
    return batches


def _scores(sim: str, x: Tensor, mask: Tensor | None, self_term: Tensor | None, y: Tensor, y_sq: Tensor) -> Tensor:
    if sim == "ed":
        return energy_scores(x, mask, y, y_sq, self_term)
    if sim == "centre":
        return centre_scores(x, y, y_sq)
    return cosine_scores(x, y)


def _scan(sim: str, queries: QueryCloud, docs: Tensor, k: int, device: str | torch.device, dtype: torch.dtype,
          batch_queries: int, budget_gb: float, timings: dict | None, gold: Tensor | None = None):
    """One pass over the corpus: each query's top-k and, if ``gold`` is given, the gold ranks."""
    device = torch.device(device)
    n_q, n_docs = len(queries), docs.shape[0]
    k = min(k, n_docs)
    clock = Stopwatch(device)

    batches = _query_batches(sim, queries, device, dtype, batch_queries)
    rows = max(b[1].shape[0] * (b[1].shape[1] if sim == "ed" else 1) for b in batches)
    chunk = min(n_docs, _doc_chunk(rows, docs.shape[1], budget_gb, torch.finfo(dtype).bits // 8))
    if gold is not None:
        # Each gold document's own score, then a count of the documents that beat it.
        gold = gold.to(device)
        gold_s = torch.zeros(gold.shape, device=device, dtype=dtype)
        above = torch.zeros(gold.shape, device=device, dtype=torch.long)
        for idx, x, mask, self_term in batches:
            b = torch.arange(len(idx), device=device)
            y = docs[gold[idx].clamp_min(0).flatten().cpu()].to(device, dtype)
            s = _scores(sim, x, mask, self_term, y, (y * y).sum(1)).view(len(idx), len(idx), -1)
            gold_s[idx] = s[b, b]
    prepare_s = clock.lap()

    best_s = torch.full((n_q, k), -torch.inf, device=device, dtype=dtype)
    best_i = torch.zeros((n_q, k), device=device, dtype=torch.long)
    for start in range(0, n_docs, chunk):
        y = docs[start : start + chunk].to(device, dtype)
        y_sq = (y * y).sum(1)
        for idx, x, mask, self_term in batches:
            s = _scores(sim, x, mask, self_term, y, y_sq)
            top_s, top_i = torch.topk(s, min(k, s.shape[1]), dim=1)
            merged_s = torch.cat([best_s[idx], top_s], dim=1)
            merged_i = torch.cat([best_i[idx], top_i + start], dim=1)
            keep_s, keep = torch.topk(merged_s, k, dim=1)
            best_s[idx], best_i[idx] = keep_s, merged_i.gather(1, keep)
            if gold is not None:
                local = gold[idx] - start
                here = (gold[idx] >= 0) & (local >= 0) & (local < s.shape[1])
                for c in range(gold.shape[1]):
                    t = gold_s[idx, c][:, None]
                    # The gold document itself is not counted, whatever round-off does to its score here.
                    own = (s.gather(1, local[:, c : c + 1].clamp(0, s.shape[1] - 1)) > t).squeeze(1) & here[:, c]
                    above[idx, c] += (s > t).sum(1) - own.long()
    best_s, best_i = best_s.cpu(), best_i.cpu()
    if timings is not None:
        timings.update(prepare_s=prepare_s, score_s=clock.lap())
    ranks = None if gold is None else (above + 1).masked_fill(gold < 0, 0).cpu()
    return best_s, best_i, ranks


@torch.inference_mode()
def retrieve(sim: str, queries: QueryCloud, docs: Tensor, k: int = 1000,
             device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32,
             batch_queries: int = 128, budget_gb: float = 4.0,
             timings: dict | None = None) -> tuple[Tensor, Tensor]:
    """Top-k documents per query. ``sim`` is "ed", "cos" or "centre".

    "centre" is the negated distance from the query's mean token vector: energy distance
    with the token cloud collapsed to its centre.

    Returns (scores [Q, k], doc indices [Q, k]) on the CPU, rows in query order, best first.
    If ``timings`` is given it receives ``prepare_s`` (batching queries, moving them to the
    device, query self term) and ``score_s`` (scoring every chunk and merging the top-k).
    """
    best_s, best_i, _ = _scan(sim, queries, docs, k, device, dtype, batch_queries, budget_gb, timings)
    return best_s, best_i


@torch.inference_mode()
def retrieve_with_ranks(sim: str, queries: QueryCloud, docs: Tensor, gold: Tensor, k: int = 1000,
                        device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32,
                        batch_queries: int = 128, budget_gb: float = 4.0,
                        timings: dict | None = None) -> tuple[Tensor, Tensor, Tensor]:
    """``retrieve`` plus the exact rank of each gold document in the whole corpus.

    ``gold`` is [Q, G] document rows, -1 where a query has fewer than G gold documents.
    A rank is 1 + the number of other documents with a strictly higher score (0 for a -1
    entry), so it is known even when the document is far outside the top-k.
    """
    return _scan(sim, queries, docs, k, device, dtype, batch_queries, budget_gb, timings, gold)


def retrieve_reference(sim: str, queries: QueryCloud, docs: Tensor, k: int = 1000) -> tuple[Tensor, Tensor]:
    """Same output as ``retrieve`` from the literal float64 formulas and a full sort."""
    if sim == "ed":
        scores = reference_scores(queries.clouds(), docs)
    else:
        q = torch.stack([c.double().mean(0) for c in queries.clouds()])
        scores = -torch.cdist(q, docs.double()) if sim == "centre" else cosine_scores(q, docs.double())
    top_s, top_i = torch.sort(scores, dim=1, descending=True, stable=True)
    k = min(k, docs.shape[0])
    return top_s[:, :k], top_i[:, :k]


def to_run(scores: Tensor, indices: Tensor, query_ids: list[str], doc_ids: list[str]) -> dict[str, dict[str, float]]:
    """pytrec_eval run: {query id: {doc id: score}}.

    A document with the query's own id is dropped, as BEIR does: in datasets such as ArguAna
    the query is itself a corpus entry and would otherwise always rank first.
    """
    scores, indices = scores.tolist(), indices.tolist()
    return {q: {doc_ids[j]: s for j, s in zip(indices[r], scores[r]) if doc_ids[j] != q}
            for r, q in enumerate(query_ids)}
