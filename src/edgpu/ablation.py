from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
from torch import Tensor

from . import components as C
from .data import CACHE, load_subset
from .encode import QueryCloud, _cache_tag
from .energy import cosine_scores, energy_scores, pooled
from .retrieve import retrieve

SCORINGS = ("ed", "centre", "cos")


@dataclass
class Vectors:
    query_ids: list[str]
    queries: QueryCloud
    docs: Tensor
    relevant: Tensor
    source: str


def relevant_rows(qrels: dict[str, dict[str, int]], query_ids: list[str], doc_ids: list[str]) -> Tensor:
    row = {d: i for i, d in enumerate(doc_ids)}
    rows = [[row[d] for d, s in qrels[q].items() if s >= 1] for q in query_ids]
    out = torch.full((len(rows), max(map(len, rows))), -1, dtype=torch.long)
    for i, r in enumerate(rows):
        out[i, : len(r)] = torch.tensor(r)
    return out


def vectors_path(run: str, subset: str = "report50k") -> Path:
    r = C.RUNS[run]
    pattern = f"{_cache_tag(r.path)}__{subset}__*__L{r.max_seq_len}.pt"
    return sorted((CACHE / "emb").glob(pattern), key=lambda p: ("__cuda" not in p.name, p.name))[0]


def load_vectors(run: str, subset: str = "report50k") -> Vectors:
    path = vectors_path(run, subset)
    d = torch.load(path)
    relevant = relevant_rows(load_subset(subset).qrels, d["query_ids"], d["doc_ids"])
    return Vectors(d["query_ids"], QueryCloud(d["flat"], d["lengths"]), d["docs"], relevant, path.name)


def matrix_path(kind: str, run: str) -> Path:
    return CACHE / "components" / f"{kind}__{C.RUNS[run].model}.pt"


def _batches(queries: QueryCloud, rows: int, per_token: bool = True) -> Iterator[Tensor]:
    order = torch.argsort(queries.lengths, descending=True, stable=True)
    start = 0
    while start < len(order):
        size = max(1, rows // int(queries.lengths[order[start]]) if per_token else rows)
        yield order[start : start + size]
        start += size


def _rows(budget_gb: float, row_bytes: int) -> int:
    return max(1, int(budget_gb * 2**30 / row_bytes))


@torch.inference_mode()
def exact_margins(sim: str, queries: QueryCloud, docs: Tensor, relevant: Tensor,
                  device: str | torch.device = "cpu", dtype: torch.dtype = torch.float64,
                  budget_gb: float = 3.0) -> tuple[Tensor, Tensor]:
    device = torch.device(device)
    y = docs.to(device, dtype)
    y_sq = (y * y).sum(1)
    margin = torch.empty(len(queries), dtype=torch.float64)
    best = torch.empty(len(queries), dtype=torch.long)
    rows = _rows(budget_gb, int(docs.shape[0] * torch.finfo(dtype).bits / 8 * 2.5))
    for idx in _batches(queries, rows, per_token=sim == "ed"):
        x, mask = queries.padded(idx)
        x, mask = x.to(device, dtype), mask.to(device)
        s = energy_scores(x, mask, y, y_sq) if sim == "ed" else cosine_scores(pooled(x, mask), y)
        rel = relevant[idx].to(device)
        has = rel >= 0
        rel = torch.where(has, rel, rel[:, :1])
        rel_mean = (s.gather(1, rel) * has).sum(1) / has.sum(1)
        top = s.scatter_(1, rel, -torch.inf).max(1)
        margin[idx], best[idx] = (rel_mean - top.values).double().cpu(), top.indices.cpu()
    return margin, best


@torch.inference_mode()
def top_wrong(sim: str, queries: QueryCloud, docs: Tensor, relevant: Tensor, n_wrong: int = 200,
              device: str | torch.device = "cpu") -> Tensor:
    k = min(n_wrong + relevant.shape[1], docs.shape[0])
    _, idx = retrieve(sim, queries, docs, k, device)
    is_rel = (idx[:, :, None] == relevant[:, None, :]).any(-1)
    order = torch.argsort(is_rel.long(), dim=1, stable=True)
    wrong = idx.gather(1, order).masked_fill(is_rel.gather(1, order), -1)
    if wrong.shape[1] < n_wrong:
        wrong = torch.nn.functional.pad(wrong, (0, n_wrong - wrong.shape[1]), value=-1)
    return wrong[:, :n_wrong]


def column_means(queries: QueryCloud, docs: Tensor) -> tuple[Tensor, Tensor]:
    return queries.flat.mean(0, dtype=torch.float64).float(), docs.mean(0, dtype=torch.float64).float()


def ablate(queries: QueryCloud, docs: Tensor, column: int) -> tuple[QueryCloud, Tensor]:
    mq, md = column_means(queries, docs)
    flat, docs = queries.flat.clone(), docs.clone()
    flat[:, column], docs[:, column] = mq[column], md[column]
    return QueryCloud(flat, queries.lengths), docs


def _ed_changes(x: Tensor, mask: Tensor, y: Tensor, gap_sq: Tensor) -> tuple[Tensor, Tensor]:
    w = mask.to(x.dtype)
    w = w / w.sum(1, keepdim=True)
    e = (x[:, :, None, :] - y[:, None, :, :]).square_()
    d2 = e.sum(-1, keepdim=True)
    dist = d2.sqrt()
    e.neg_().add_(gap_sq)
    e.div_((e + d2).clamp_min_(0).sqrt_().add_(dist).clamp_min_(torch.finfo(x.dtype).tiny))
    change = e.mul_(w[:, :, None, None]).sum(1)
    return -2 * (dist.squeeze(-1) * w[:, :, None]).sum(1), change.mul_(-2)


def _cos_changes(q: Tensor, y: Tensor, mq: Tensor, md: Tensor) -> tuple[Tensor, Tensor]:
    dot, qq, yy = (q[:, None, :] * y).sum(-1), (q * q).sum(-1), (y * y).sum(-1)
    base = dot / (qq[:, None] * yy).sqrt()
    qq_j = qq[:, None] - q * q + mq * mq
    yy_j = (y * y).neg_().add_(yy[:, :, None]).add_(md * md)
    dot_j = (q[:, None, :] * y).neg_().add_(dot[:, :, None]).add_(mq * md)
    return base, dot_j.div_(yy_j.mul_(qq_j[:, None, :]).sqrt_()).sub_(base[:, :, None])


@torch.inference_mode()
def ablation_changes(sim: str, queries: QueryCloud, docs: Tensor, relevant: Tensor, wrong: Tensor,
                     device: str | torch.device = "cpu", dtype: torch.dtype = torch.float64,
                     budget_gb: float = 3.0) -> tuple[Tensor, Tensor]:
    device = torch.device(device)
    g = relevant.shape[1]
    cand = torch.cat([relevant, wrong], 1)
    y_all = docs.to(device, dtype)
    mq, md = (m.to(device, dtype) for m in column_means(queries, docs))
    change_out = torch.empty(len(queries), docs.shape[1])
    margin_out = torch.empty(len(queries), dtype=torch.float64)
    rows = _rows(budget_gb, int(cand.shape[1] * docs.shape[1] * torch.finfo(dtype).bits / 8 * 3.5))
    for idx in _batches(queries, rows, per_token=sim == "ed"):
        x, mask = queries.padded(idx)
        x, mask = x.to(device, dtype), mask.to(device)
        c = cand[idx].to(device)
        y = y_all[c.clamp_min(0)]
        base, change = (_ed_changes(x, mask, y, (mq - md) ** 2) if sim == "ed"
                        else _cos_changes(pooled(x, mask), y, mq, md))
        has_rel, has_wrong = c[:, :g] >= 0, c[:, g:] >= 0
        n_rel = has_rel.sum(1, keepdim=True)
        best = base[:, g:].masked_fill(~has_wrong, -torch.inf).amax(1, keepdim=True)
        behind = (base[:, g:] - best).masked_fill(~has_wrong, -torch.inf)
        rel_change = (change[:, :g] * has_rel[:, :, None]).sum(1) / n_rel
        wrong_change = change[:, g:].add_(behind[:, :, None]).amax(1)
        change_out[idx] = (rel_change - wrong_change).float().cpu()
        margin_out[idx] = ((base[:, :g] * has_rel).sum(1) / n_rel.squeeze(1) - best.squeeze(1)).double().cpu()
    return change_out, margin_out


def exact_ablation_changes(sim: str, queries: QueryCloud, docs: Tensor, relevant: Tensor, columns: Sequence[int],
                           device: str | torch.device = "cpu", dtype: torch.dtype = torch.float64,
                           budget_gb: float = 3.0) -> tuple[Tensor, Tensor]:
    before, _ = exact_margins(sim, queries, docs, relevant, device, dtype, budget_gb)
    after = [exact_margins(sim, *ablate(queries, docs, j), relevant, device, dtype, budget_gb) for j in columns]
    return torch.stack([m - before for m, _ in after], 1), torch.stack([row for _, row in after], 1)


def validation(change: Tensor, wrong: Tensor, exact: Tensor, exact_wrong: Tensor, columns: Sequence[int]) -> dict:
    off = (change[:, list(columns)].double() - exact).abs()
    outside = ~(exact_wrong[:, :, None] == wrong[:, None, :]).any(-1)
    return {
        "columns": list(columns), "n_candidates_wrong": wrong.shape[1],
        "max_abs_discrepancy": float(off.max()),
        "max_abs_discrepancy_best_wrong_inside": float(off[~outside].max()),
        "mean_abs_discrepancy": float(off.mean()),
        "share_best_wrong_outside_candidates": float(outside.double().mean()),
        "questions_with_best_wrong_outside": int(outside.any(1).sum()),
        "mean_abs_change_exact": float(exact.abs().mean()),
        "per_column": {"max_abs_discrepancy": off.amax(0).tolist(), "share_outside": outside.double().mean(0).tolist(),
                       "mean_abs_change_exact": exact.abs().mean(0).tolist()},
    }


@torch.inference_mode()
def split_margin(sim: str, queries: QueryCloud, docs: Tensor, relevant: Tensor, wrong: Tensor,
                 device: str | torch.device = "cpu", dtype: torch.dtype = torch.float64,
                 batch_rows: int = 20_000) -> Tensor:
    device = torch.device(device)
    y_all = docs.to(device, dtype)
    out = torch.empty(len(queries), docs.shape[1], dtype=torch.float64)
    for idx in _batches(queries, batch_rows):
        x, mask = queries.padded(idx)
        x, mask = x.to(device, dtype), mask.to(device)
        rel = relevant[idx].to(device)
        has = rel >= 0
        pos, neg = y_all[rel.clamp_min(0)], y_all[wrong[idx].to(device)]
        if sim == "ed":
            w = mask.to(dtype)
            w = w / w.sum(1, keepdim=True)
            far, near = x - neg[:, None, :], x[:, :, None, :] - pos[:, None, :, :]
            both = far.norm(dim=-1)[:, :, None] + near.norm(dim=-1)
            token_parts = (far.square()[:, :, None, :] - near.square()) / both[..., None]
            parts = 2 * (token_parts * w[:, :, None, None]).sum(1)
        else:
            unit = torch.nn.functional.normalize
            parts = unit(pooled(x, mask), dim=-1)[:, None, :] * (unit(pos, dim=-1) - unit(neg, dim=-1)[:, None, :])
        out[idx] = ((parts * has[:, :, None]).sum(1) / has.sum(1, keepdim=True)).double().cpu()
    return out


def column_summary(matrix) -> dict[str, list[float]]:
    m = np.asarray(matrix, dtype=np.float64)
    return {"mean": m.mean(0).tolist(), "se": (m.std(0, ddof=1) / math.sqrt(len(m))).tolist(),
            "mean_abs": np.abs(m).mean(0).tolist()}


def compare_columns(matrix, columns: Sequence[int], n_random: int = 1000, seed: int = 0,
                    matched_on: np.ndarray | None = None, bins: int = 10) -> dict:
    m = np.asarray(matrix, dtype=np.float64)
    columns = sorted(set(int(j) for j in columns))
    rng = np.random.default_rng(seed)
    if matched_on is None:
        draws = np.argsort(rng.random((n_random, m.shape[1])), axis=1)[:, : len(columns)]
    else:
        bin_of = np.searchsorted(np.quantile(matched_on, np.linspace(0, 1, bins + 1)[1:-1]), matched_on, side="right")
        draws = np.empty((n_random, len(columns)), dtype=int)
        for b in np.unique(bin_of[columns]):
            slots, pool = np.nonzero(bin_of[columns] == b)[0], np.nonzero(bin_of == b)[0]
            draws[:, slots] = pool[np.argsort(rng.random((n_random, len(pool))), axis=1)[:, : len(slots)]]
    out: dict = {"columns": columns, "n_random": n_random, "seed": seed, "matched": matched_on is not None}
    for name, effect in (("mean_abs", np.abs(m).mean(0)), ("mean", m.mean(0))):
        listed, random = float(effect[columns].mean()), effect[draws].mean(1)
        low, high = np.quantile(random, [0.025, 0.975])
        out[name] = {"listed": listed, "random_mean": float(random.mean()), "random_sd": float(random.std(ddof=1)),
                     "random_95": [float(low), float(high)],
                     "share_random_at_least": float((1 + (random >= listed).sum()) / (1 + n_random)),
                     "share_random_at_most": float((1 + (random <= listed).sum()) / (1 + n_random))}
    return out


def by_winner(matrix, w: np.ndarray, margin: np.ndarray | None = None) -> dict:
    m = np.asarray(matrix, dtype=np.float64)
    if margin is not None:
        design = np.column_stack([np.ones(len(m)), np.asarray(margin, dtype=np.float64)])
        m = m - design @ np.linalg.lstsq(design, m, rcond=None)[0]
    a, b = m[w > 0], m[w < 0]
    diff, se = a.mean(0) - b.mean(0), np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))
    return {"n_ed_winners": len(a), "n_cos_winners": len(b),
            "ed_winners": {"mean": a.mean(0).tolist(), "mean_abs": np.abs(a).mean(0).tolist()},
            "cos_winners": {"mean": b.mean(0).tolist(), "mean_abs": np.abs(b).mean(0).tolist()},
            "difference": {"mean": diff.tolist(), "se": se.tolist()},
            "n_columns_beyond_1.96_se": int((np.abs(diff) > 1.96 * se).sum())}


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    mean, half = float(d.mean()), 1.96 * float(d.std(ddof=1)) / math.sqrt(len(d))
    return {"mean": mean, "ci95": [mean - half, mean + half]}


def scoring_contrasts(scores: dict[str, np.ndarray]) -> dict:
    return {"ndcg10": {s: float(np.mean(scores[s])) for s in SCORINGS},
            "tokens": paired(scores["ed"], scores["centre"]),
            "distance": paired(scores["centre"], scores["cos"])}


def decompose(ed_model: dict[str, np.ndarray], cos_model: dict[str, np.ndarray]) -> dict:
    total = np.asarray(ed_model["ed"], dtype=np.float64) - np.asarray(cos_model["cos"], dtype=np.float64)
    steps = {
        "scoring_changed_in_ed_model": {"tokens": (ed_model["ed"], ed_model["centre"]),
                                        "distance": (ed_model["centre"], ed_model["cos"]),
                                        "weights": (ed_model["cos"], cos_model["cos"])},
        "scoring_changed_in_cos_model": {"weights": (ed_model["ed"], cos_model["ed"]),
                                         "tokens": (cos_model["ed"], cos_model["centre"]),
                                         "distance": (cos_model["centre"], cos_model["cos"])},
    }
    orders = {}
    for name, parts in steps.items():
        orders[name] = {part: paired(a, b) for part, (a, b) in parts.items()}
        summed = sum(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64) for a, b in parts.values())
        orders[name]["sum_of_parts"] = float(summed.mean())
        orders[name]["max_abs_residual"] = float(np.abs(summed - total).max())
    return {"total": paired(ed_model["ed"], cos_model["cos"]),
            "weights": {s: paired(ed_model[s], cos_model[s]) for s in SCORINGS}, "orders": orders}
