from __future__ import annotations

import torch
from torch import Tensor

from .encode import DocCloud, QueryCloud
from .energy import (centre_scores, cosine_scores, energy_scores, energy_scores_clouds, pooled, reference_scores,
                     self_term)
from .timing import Stopwatch


def _doc_chunk(n_rows: int, dim: int, budget_gb: float, itemsize: int) -> int:
    budget = budget_gb * 2**30
    return max(1, int(min(budget / (n_rows * itemsize * 2.5), budget / (dim * itemsize * 3))))


def _query_batches(sim: str, queries: QueryCloud, device: torch.device, dtype: torch.dtype,
                   batch_queries: int) -> list[tuple]:
    order = torch.argsort(queries.lengths, descending=True, stable=True)
    batches = []
    for i in range(0, len(queries), batch_queries):
        idx = order[i : i + batch_queries]
        x, mask = queries.padded(idx)
        x, mask, idx = x.to(device, dtype), mask.to(device), idx.to(device)
        if sim in ("ed", "ed-cloud"):
            batches.append((idx, x, mask, self_term(x, mask)))
        else:
            batches.append((idx, pooled(x, mask), None, None))
    return batches


def _scores(sim: str, x: Tensor, mask: Tensor | None, self_term: Tensor | None, y: Tensor, y_sq: Tensor) -> Tensor:
    if sim == "ed":
        return energy_scores(x, mask, y, y_sq, self_term)
    if sim == "centre":
        return centre_scores(x, y, y_sq)
    return cosine_scores(x, y)


def _keep_best(best_s: Tensor, best_i: Tensor, idx: Tensor, scores: Tensor, doc_index: Tensor | int, k: int) -> None:
    top_s, top_i = torch.topk(scores, min(k, scores.shape[1]), dim=1)
    top_i = top_i + doc_index if isinstance(doc_index, int) else doc_index[top_i]
    merged_s = torch.cat([best_s[idx], top_s], dim=1)
    merged_i = torch.cat([best_i[idx], top_i], dim=1)
    keep_s, keep = torch.topk(merged_s, k, dim=1)
    best_s[idx], best_i[idx] = keep_s, merged_i.gather(1, keep)


def _doc_cloud_chunks(lengths: Tensor, tokens: int) -> list[Tensor]:
    order = torch.argsort(lengths, descending=True, stable=True)
    chunks, i = [], 0
    while i < len(order):
        n = max(1, tokens // max(1, int(lengths[order[i]])))
        chunks.append(order[i : i + n])
        i += n
    return chunks


def _self_terms(y: Tensor, mask: Tensor, max_tokens: int = 2**15) -> Tensor:
    step = max(1, max_tokens // y.shape[1])
    return torch.cat([self_term(y[i : i + step], mask[i : i + step]) for i in range(0, len(y), step)])


def _scan(sim: str, queries: QueryCloud, docs: Tensor | DocCloud, k: int, device: str | torch.device,
          dtype: torch.dtype, batch_queries: int, budget_gb: float, timings: dict | None, gold: Tensor | None = None,
          cloud_backend: str = "torch"):
    device = torch.device(device)
    if cloud_backend not in ("torch", "numba") or (cloud_backend != "torch" and sim != "ed-cloud"):
        raise ValueError("numba backend is only supported for ed-cloud")
    if cloud_backend == "numba" and (device.type != "cuda" or dtype != torch.float32):
        raise ValueError("numba backend requires float32 CUDA scoring")
    cloud_docs = sim == "ed-cloud"
    if cloud_docs and gold is not None:
        raise ValueError("gold ranks are not implemented for document clouds")
    n_q, n_docs = len(queries), len(docs) if cloud_docs else docs.shape[0]
    dim = docs.flat.shape[1] if cloud_docs else docs.shape[1]
    k = min(k, n_docs)
    clock = Stopwatch(device)

    batches = _query_batches(sim, queries, device, dtype, batch_queries)
    rows = max(b[1].shape[0] * (b[1].shape[1] if sim in ("ed", "ed-cloud") else 1) for b in batches)
    chunk = _doc_chunk(rows, dim, budget_gb, torch.finfo(dtype).bits // 8)
    if not cloud_docs:
        chunk = min(n_docs, chunk)
    if gold is not None:
        gold = gold.to(device)
        gold_s = torch.zeros(gold.shape, device=device, dtype=dtype)
        above = torch.zeros(gold.shape, device=device, dtype=torch.long)
        for idx, x, mask, x_self in batches:
            b = torch.arange(len(idx), device=device)
            y = docs[gold[idx].clamp_min(0).flatten().cpu()].to(device, dtype)
            s = _scores(sim, x, mask, x_self, y, (y * y).sum(1)).view(len(idx), len(idx), -1)
            gold_s[idx] = s[b, b]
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
                s = energy_scores_clouds(x, mask, y, y_mask, y_sq, x_self, y_self, cloud_backend=cloud_backend)
                _keep_best(best_s, best_i, idx, s, doc_idx, k)
    else:
        for start in range(0, n_docs, chunk):
            y = docs[start : start + chunk].to(device, dtype)
            y_sq = (y * y).sum(1)
            for idx, x, mask, x_self in batches:
                s = _scores(sim, x, mask, x_self, y, y_sq)
                _keep_best(best_s, best_i, idx, s, start, k)
                if gold is not None:
                    local = gold[idx] - start
                    here = (gold[idx] >= 0) & (local >= 0) & (local < s.shape[1])
                    for c in range(gold.shape[1]):
                        t = gold_s[idx, c][:, None]
                        own = (s.gather(1, local[:, c : c + 1].clamp(0, s.shape[1] - 1)) > t).squeeze(1) & here[:, c]
                        above[idx, c] += (s > t).sum(1) - own.long()
    best_s, best_i = best_s.cpu(), best_i.cpu()
    if timings is not None:
        timings.update(prepare_s=prepare_s, score_s=clock.lap())
    ranks = None if gold is None else (above + 1).masked_fill(gold < 0, 0).cpu()
    return best_s, best_i, ranks


@torch.inference_mode()
def retrieve(sim: str, queries: QueryCloud, docs: Tensor | DocCloud, k: int = 1000,
             device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32,
             batch_queries: int = 128, budget_gb: float = 4.0,
             timings: dict | None = None, cloud_backend: str = "torch") -> tuple[Tensor, Tensor]:
    best_s, best_i, _ = _scan(sim, queries, docs, k, device, dtype, batch_queries, budget_gb, timings,
                              cloud_backend=cloud_backend)
    return best_s, best_i


@torch.inference_mode()
def retrieve_with_ranks(sim: str, queries: QueryCloud, docs: Tensor, gold: Tensor, k: int = 1000,
                        device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32,
                        batch_queries: int = 128, budget_gb: float = 4.0,
                        timings: dict | None = None) -> tuple[Tensor, Tensor, Tensor]:
    return _scan(sim, queries, docs, k, device, dtype, batch_queries, budget_gb, timings, gold)


def retrieve_reference(sim: str, queries: QueryCloud, docs: Tensor | DocCloud,
                       k: int = 1000) -> tuple[Tensor, Tensor]:
    if sim == "ed-cloud":
        scores = reference_scores(queries.clouds(), docs.clouds())
    elif sim == "ed":
        scores = reference_scores(queries.clouds(), docs)
    else:
        q = torch.stack([c.double().mean(0) for c in queries.clouds()])
        scores = -torch.cdist(q, docs.double()) if sim == "centre" else cosine_scores(q, docs.double())
    top_s, top_i = torch.sort(scores, dim=1, descending=True, stable=True)
    k = min(k, scores.shape[1])
    return top_s[:, :k], top_i[:, :k]


def to_run(scores: Tensor, indices: Tensor, query_ids: list[str], doc_ids: list[str]) -> dict[str, dict[str, float]]:
    scores, indices = scores.tolist(), indices.tolist()
    return {q: {doc_ids[j]: s for j, s in zip(indices[r], scores[r]) if doc_ids[j] != q}
            for r, q in enumerate(query_ids)}
