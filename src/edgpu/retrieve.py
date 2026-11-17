"""Score every query against every document and keep each query's top-k.

Queries are grouped into length-sorted batches (so little padding is computed) and the
corpus is processed in chunks sized from a memory budget. The top-k is kept on the scoring
device and merged chunk by chunk, so the full [Q, N] score table never exists.
"""

from __future__ import annotations

import time

import torch
from torch import Tensor

from .encode import QueryCloud
from .energy import cosine_scores, energy_scores, pooled, query_self_term, reference_scores


class _Clock:
    """Stopwatch that waits for queued GPU work before reading the time."""

    def __init__(self, device: torch.device):
        self.device = device
        self.last = self._now()

    def _now(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def lap(self) -> float:
        now = self._now()
        elapsed, self.last = now - self.last, now
        return elapsed


def _doc_chunk(n_rows: int, dim: int, budget_gb: float, itemsize: int) -> int:
    # Two things must fit in the budget. The [rows, chunk] score table: 2.5x covers it and
    # the matmul's own output (measured peak was 2.1x on a 2080 Ti). And the chunk's own
    # vectors: 3x covers them, the temporary for their squared lengths, and cosine's
    # normalised copy. Cosine has few rows, so without the second limit its chunk would be
    # millions of documents and the vectors alone would overflow the GPU.
    budget = budget_gb * 2**30
    return max(1, int(min(budget / (n_rows * itemsize * 2.5), budget / (dim * itemsize * 3))))


@torch.inference_mode()
def retrieve(sim: str, queries: QueryCloud, docs: Tensor, k: int = 1000,
             device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32,
             batch_queries: int = 128, budget_gb: float = 4.0,
             timings: dict | None = None) -> tuple[Tensor, Tensor]:
    """Top-k documents per query. ``sim`` is "ed" or "cos".

    Returns (scores [Q, k], doc indices [Q, k]) on the CPU, rows in query order, best first.
    If ``timings`` is given it receives ``prepare_s`` (batching queries, moving them to the
    device, query self term) and ``score_s`` (scoring every chunk and merging the top-k).
    """
    device = torch.device(device)
    n_q, n_docs = len(queries), docs.shape[0]
    k = min(k, n_docs)
    clock = _Clock(device)

    order = torch.argsort(queries.lengths, descending=True, stable=True)
    batches = []
    for i in range(0, n_q, batch_queries):
        idx = order[i : i + batch_queries]
        x, mask = queries.padded(idx)
        x, mask, idx = x.to(device, dtype), mask.to(device), idx.to(device)
        if sim == "ed":
            batches.append((idx, x, mask, query_self_term(x, mask)))
        else:
            batches.append((idx, pooled(x, mask), None, None))

    rows = max(b[1].shape[0] * (b[1].shape[1] if sim == "ed" else 1) for b in batches)
    chunk = min(n_docs, _doc_chunk(rows, docs.shape[1], budget_gb, torch.finfo(dtype).bits // 8))
    prepare_s = clock.lap()

    best_s = torch.full((n_q, k), -torch.inf, device=device, dtype=dtype)
    best_i = torch.zeros((n_q, k), device=device, dtype=torch.long)
    for start in range(0, n_docs, chunk):
        y = docs[start : start + chunk].to(device, dtype)
        y_sq = (y * y).sum(1)
        for idx, x, mask, self_term in batches:
            if sim == "ed":
                s = energy_scores(x, mask, y, y_sq, self_term)
            else:
                s = cosine_scores(x, y)
            top_s, top_i = torch.topk(s, min(k, s.shape[1]), dim=1)
            merged_s = torch.cat([best_s[idx], top_s], dim=1)
            merged_i = torch.cat([best_i[idx], top_i + start], dim=1)
            keep_s, keep = torch.topk(merged_s, k, dim=1)
            best_s[idx], best_i[idx] = keep_s, merged_i.gather(1, keep)
    best_s, best_i = best_s.cpu(), best_i.cpu()
    if timings is not None:
        timings.update(prepare_s=prepare_s, score_s=clock.lap())
    return best_s, best_i


def retrieve_reference(sim: str, queries: QueryCloud, docs: Tensor, k: int = 1000) -> tuple[Tensor, Tensor]:
    """Same output as ``retrieve`` from the literal float64 formulas and a full sort."""
    if sim == "ed":
        scores = reference_scores(queries.clouds(), docs)
    else:
        q = torch.stack([c.double().mean(0) for c in queries.clouds()])
        scores = cosine_scores(q, docs.double())
    top_s, top_i = torch.sort(scores, dim=1, descending=True, stable=True)
    k = min(k, docs.shape[0])
    return top_s[:, :k], top_i[:, :k]


def to_run(scores: Tensor, indices: Tensor, query_ids: list[str], doc_ids: list[str]) -> dict[str, dict[str, float]]:
    """pytrec_eval run: {query id: {doc id: score}}."""
    scores, indices = scores.tolist(), indices.tolist()
    return {q: {doc_ids[j]: s for j, s in zip(indices[r], scores[r])} for r, q in enumerate(query_ids)}
