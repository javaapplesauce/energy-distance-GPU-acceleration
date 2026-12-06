"""Do the models use a column, and which part of energy distance makes the difference?

Stage 5 of the component analysis (``docs/next_steps.md`` section 4). The earlier stages show
association: a column is larger for one group of questions. Three checks here ask about causes.

* **Ablation.** Set one column to its average, in the query tokens and in the passages, and
  score again. The outcome is the change in each question's **margin**: the mean over its
  relevant passages of score(relevant) - score(best non-relevant passage).
* **Exact split.** Both scores divide over the 768 columns with no approximation, so every
  column gets its part of the margin between a relevant passage and the best wrong one.
* **Decomposition.** ED with an ED-trained model differs from cosine with a cosine-trained
  model in three ways: all tokens instead of their centre, distance instead of angle, and the
  trained weights. Scoring every model three ways separates them.

Everything works on copies of cached vectors: nothing is encoded, and the scoring functions
of ``energy.py`` are used as they are.
"""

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

SCORINGS = ("ed", "centre", "cos")  # exact energy distance, distance from the mean token vector, cosine


# ----------------------------------------------------------------------------- vectors and margins


@dataclass
class Vectors:
    """One model's cached vectors of a sample, and where each question's relevant passages are."""

    query_ids: list[str]
    queries: QueryCloud
    docs: Tensor  # [N, d] float32
    relevant: Tensor  # [Q, G] passage rows, -1 where a question has fewer than G relevant passages
    source: str  # name of the cache file the vectors came from


def relevant_rows(qrels: dict[str, dict[str, int]], query_ids: list[str], doc_ids: list[str]) -> Tensor:
    """Rows of every question's relevant passages, [Q, G] long, padded with -1."""
    row = {d: i for i, d in enumerate(doc_ids)}
    rows = [[row[d] for d, s in qrels[q].items() if s >= 1] for q in query_ids]
    out = torch.full((len(rows), max(map(len, rows))), -1, dtype=torch.long)
    for i, r in enumerate(rows):
        out[i, : len(r)] = torch.tensor(r)
    return out


def vectors_path(run: str, subset: str = "report50k") -> Path:
    """The cache file with a ``components.RUNS`` model's vectors of a named sample.

    ``encode.embed_subset`` names its cache after the device that encoded it, so the file of
    any device is taken: a GPU's before the CPU's, the lowest index first. The name also holds
    the time the weights were written, so a retrained model never matches old vectors.
    """
    r = C.RUNS[run]
    pattern = f"{_cache_tag(r.path)}__{subset}__*__L{r.max_seq_len}.pt"
    paths = sorted((CACHE / "emb").glob(pattern), key=lambda p: ("__cuda" not in p.name, p.name))
    if not paths:
        raise FileNotFoundError(f"no cached vectors match {pattern}; scripts/evaluate.py --subset {subset} writes them")
    return paths[0]


def load_vectors(run: str, subset: str = "report50k") -> Vectors:
    """Cached vectors of a ``components.RUNS`` model on a named sample. Nothing is encoded here."""
    path = vectors_path(run, subset)
    d = torch.load(path)
    relevant = relevant_rows(load_subset(subset).qrels, d["query_ids"], d["doc_ids"])
    return Vectors(d["query_ids"], QueryCloud(d["flat"], d["lengths"]), d["docs"], relevant, path.name)


def matrix_path(kind: str, run: str) -> Path:
    """Where ``scripts/component_ablation.py`` keeps a model's [Q, d] matrix. ``kind`` is
    "ablation" or "split", ``run`` a key of ``components.RUNS``. The file is a dict:
    ``query_ids``, ``matrix`` [Q, d] float32, ``margin`` [Q] float64 (before ablation),
    ``wrong`` (rows of the wrong passages used) and ``info`` (settings and timings)."""
    return CACHE / "components" / f"{kind}__{C.RUNS[run].model}.pt"


def _batches(queries: QueryCloud, rows: int, per_token: bool = True) -> Iterator[Tensor]:
    """Question indices, longest question first, in batches of at most ``rows`` padded token rows
    (or ``rows`` questions when a question is one row)."""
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
    """Every question's margin from scoring all passages with the scoring functions as they are.

    ``sim`` is "ed" or "cos". Returns (margin [Q] float64, row of the best wrong passage [Q])
    on the CPU. Float64 by default: the vectors are the cached float32 ones, but the margin is
    then free of round-off, which is what an answer key should be.
    """
    device = torch.device(device)
    y = docs.to(device, dtype)
    y_sq = (y * y).sum(1)
    margin = torch.empty(len(queries), dtype=torch.float64)
    best = torch.empty(len(queries), dtype=torch.long)
    # The [rows, N] score table, with 2.5x for the kernel's own temporaries as in ``retrieve``.
    rows = _rows(budget_gb, int(docs.shape[0] * torch.finfo(dtype).bits / 8 * 2.5))
    for idx in _batches(queries, rows, per_token=sim == "ed"):
        x, mask = queries.padded(idx)
        x, mask = x.to(device, dtype), mask.to(device)
        s = energy_scores(x, mask, y, y_sq) if sim == "ed" else cosine_scores(pooled(x, mask), y)
        rel = relevant[idx].to(device)
        has = rel >= 0
        rel = torch.where(has, rel, rel[:, :1])  # a padded slot points at a real relevant passage
        rel_mean = (s.gather(1, rel) * has).sum(1) / has.sum(1)
        top = s.scatter_(1, rel, -torch.inf).max(1)
        margin[idx], best[idx] = (rel_mean - top.values).double().cpu(), top.indices.cpu()
    return margin, best


@torch.inference_mode()
def top_wrong(sim: str, queries: QueryCloud, docs: Tensor, relevant: Tensor, n_wrong: int = 200,
              device: str | torch.device = "cpu") -> Tensor:
    """Each question's best non-relevant passages in the normal (float32) ranking.

    Returns [Q, n_wrong] passage rows, best first, -1 where the corpus has too few.
    """
    k = min(n_wrong + relevant.shape[1], docs.shape[0])
    _, idx = retrieve(sim, queries, docs, k, device)
    is_rel = (idx[:, :, None] == relevant[:, None, :]).any(-1)
    order = torch.argsort(is_rel.long(), dim=1, stable=True)  # wrong passages first, ranking order kept
    wrong = idx.gather(1, order).masked_fill(is_rel.gather(1, order), -1)
    if wrong.shape[1] < n_wrong:
        wrong = torch.nn.functional.pad(wrong, (0, n_wrong - wrong.shape[1]), value=-1)
    return wrong[:, :n_wrong]


# ----------------------------------------------------------------------------- ablation


def column_means(queries: QueryCloud, docs: Tensor) -> tuple[Tensor, Tensor]:
    """What ablation writes into a column: its average over all query tokens, and its average
    over all passages. Float32 [d] each, so an ablated vector is still a float32 vector."""
    return queries.flat.mean(0, dtype=torch.float64).float(), docs.mean(0, dtype=torch.float64).float()


def ablate(queries: QueryCloud, docs: Tensor, column: int) -> tuple[QueryCloud, Tensor]:
    """Copies of the vectors in which one column says nothing: every query token holds the
    tokens' average and every passage the passages' average."""
    mq, md = column_means(queries, docs)
    flat, docs = queries.flat.clone(), docs.clone()
    flat[:, column], docs[:, column] = mq[column], md[column]
    return QueryCloud(flat, queries.lengths), docs


def _ed_changes(x: Tensor, mask: Tensor, y: Tensor, gap_sq: Tensor) -> tuple[Tensor, Tensor]:
    """Energy scores of each question's candidates and their change per ablated column.

    ``x`` [b, L, d], ``y`` [b, C, d], ``gap_sq`` [d] = (token average - passage average)^2.
    Ablating column j changes a squared token-passage distance by e_j = gap_sq_j - (x_j - y_j)^2,
    and sqrt(D + e) - sqrt(D) = e / (sqrt(D + e) + sqrt(D)), which loses no digits.
    Returns ([b, C], [b, C, d]) up to the query self term, which cancels in a margin.
    """
    w = mask.to(x.dtype)
    w = w / w.sum(1, keepdim=True)
    e = (x[:, :, None, :] - y[:, None, :, :]).square_()  # [b, L, C, d]
    d2 = e.sum(-1, keepdim=True)
    dist = d2.sqrt()
    e.neg_().add_(gap_sq)
    # The divisor is 0 only if a token equals the passage and stays equal after ablation; e is then 0 too.
    e.div_((e + d2).clamp_min_(0).sqrt_().add_(dist).clamp_min_(torch.finfo(x.dtype).tiny))
    change = e.mul_(w[:, :, None, None]).sum(1)
    return -2 * (dist.squeeze(-1) * w[:, :, None]).sum(1), change.mul_(-2)


def _cos_changes(q: Tensor, y: Tensor, mq: Tensor, md: Tensor) -> tuple[Tensor, Tensor]:
    """Cosine scores of each question's candidates and their change per ablated column.

    ``q`` [b, d] pooled queries, ``y`` [b, C, d]. Ablating column j replaces q_j by mq_j and
    y_j by md_j, which updates the dot product and both squared lengths. Returns ([b, C], [b, C, d]).
    """
    dot, qq, yy = (q[:, None, :] * y).sum(-1), (q * q).sum(-1), (y * y).sum(-1)
    base = dot / (qq[:, None] * yy).sqrt()
    qq_j = qq[:, None] - q * q + mq * mq  # [b, d]
    yy_j = (y * y).neg_().add_(yy[:, :, None]).add_(md * md)  # [b, C, d]
    dot_j = (q[:, None, :] * y).neg_().add_(dot[:, :, None]).add_(mq * md)
    return base, dot_j.div_(yy_j.mul_(qq_j[:, None, :]).sqrt_()).sub_(base[:, :, None])


@torch.inference_mode()
def ablation_changes(sim: str, queries: QueryCloud, docs: Tensor, relevant: Tensor, wrong: Tensor,
                     device: str | torch.device = "cpu", dtype: torch.dtype = torch.float64,
                     budget_gb: float = 3.0) -> tuple[Tensor, Tensor]:
    """Change in every question's margin when each column in turn is set to its average.

    Scoring all passages again for every column is 768 passes over the corpus. Here only each
    question's candidates are rescored: its relevant passages and ``wrong`` [Q, K], its best
    wrong passages before ablation (from ``top_wrong``). Within the candidates the ablated
    scores are exact in closed form, so the result differs from full rescoring only where the
    best wrong passage after ablation is outside the candidates; the margin is then too high.

    Returns (change [Q, d] float32, margin before ablation [Q] float64) on the CPU.
    """
    device = torch.device(device)
    g = relevant.shape[1]
    cand = torch.cat([relevant, wrong], 1)
    y_all = docs.to(device, dtype)
    mq, md = (m.to(device, dtype) for m in column_means(queries, docs))
    change_out = torch.empty(len(queries), docs.shape[1])
    margin_out = torch.empty(len(queries), dtype=torch.float64)
    # Either kernel holds at most three [rows, C, d] tables at once; 3.5x leaves some room.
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
        behind = (base[:, g:] - best).masked_fill(~has_wrong, -torch.inf)  # <= 0: how far each wrong passage trails
        rel_change = (change[:, :g] * has_rel[:, :, None]).sum(1) / n_rel
        wrong_change = change[:, g:].add_(behind[:, :, None]).amax(1)  # change of the best wrong score
        change_out[idx] = (rel_change - wrong_change).float().cpu()
        margin_out[idx] = ((base[:, :g] * has_rel).sum(1) / n_rel.squeeze(1) - best.squeeze(1)).double().cpu()
    return change_out, margin_out


def exact_ablation_changes(sim: str, queries: QueryCloud, docs: Tensor, relevant: Tensor, columns: Sequence[int],
                           device: str | torch.device = "cpu", dtype: torch.dtype = torch.float64,
                           budget_gb: float = 3.0) -> tuple[Tensor, Tensor]:
    """The answer key for ``ablation_changes``: ablate a column, score every passage again.

    One pass over the corpus per column, so it is only run for a few columns.
    Returns (change [Q, len(columns)] float64, row of the best wrong passage after ablation, same shape).
    """
    before, _ = exact_margins(sim, queries, docs, relevant, device, dtype, budget_gb)
    after = [exact_margins(sim, *ablate(queries, docs, j), relevant, device, dtype, budget_gb) for j in columns]
    return torch.stack([m - before for m, _ in after], 1), torch.stack([row for _, row in after], 1)


def validation(change: Tensor, wrong: Tensor, exact: Tensor, exact_wrong: Tensor, columns: Sequence[int]) -> dict:
    """How far the candidate version is from full rescoring on the validated columns, and how
    often the best wrong passage after ablation was not among the candidates."""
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


# ----------------------------------------------------------------------------- exact split over columns


@torch.inference_mode()
def split_margin(sim: str, queries: QueryCloud, docs: Tensor, relevant: Tensor, wrong: Tensor,
                 device: str | torch.device = "cpu", dtype: torch.dtype = torch.float64,
                 batch_rows: int = 20_000) -> Tensor:
    """Each column's part of the margin between a question's relevant passages and one wrong
    passage. ``wrong`` is [Q] passage rows. Returns [Q, d] float64 on the CPU; a row sums to
    the question's margin, the mean over its relevant passages y+ of score(y+) - score(y-).

    Cosine: sum_j q^_j (y^+_j - y^-_j), hats for unit length.
    Energy distance: a token x contributes ||x - y-|| - ||x - y+||, which equals
    sum_j [(x_j - y-_j)^2 - (x_j - y+_j)^2] / (||x - y-|| + ||x - y+||). The margin is twice the
    mean over the tokens; the query self term is the same for both passages and cancels.
    """
    device = torch.device(device)
    y_all = docs.to(device, dtype)
    out = torch.empty(len(queries), docs.shape[1], dtype=torch.float64)
    for idx in _batches(queries, batch_rows):
        x, mask = queries.padded(idx)
        x, mask = x.to(device, dtype), mask.to(device)
        rel = relevant[idx].to(device)
        has = rel >= 0
        pos, neg = y_all[rel.clamp_min(0)], y_all[wrong[idx].to(device)]  # [b, G, d], [b, d]
        if sim == "ed":
            w = mask.to(dtype)
            w = w / w.sum(1, keepdim=True)
            far, near = x - neg[:, None, :], x[:, :, None, :] - pos[:, None, :, :]  # [b, L, d], [b, L, G, d]
            both = far.norm(dim=-1)[:, :, None] + near.norm(dim=-1)
            token_parts = (far.square()[:, :, None, :] - near.square()) / both[..., None]
            parts = 2 * (token_parts * w[:, :, None, None]).sum(1)
        else:
            unit = torch.nn.functional.normalize
            parts = unit(pooled(x, mask), dim=-1)[:, None, :] * (unit(pos, dim=-1) - unit(neg, dim=-1)[:, None, :])
        out[idx] = ((parts * has[:, :, None]).sum(1) / has.sum(1, keepdim=True)).double().cpu()
    return out


# ----------------------------------------------------------------------------- summaries over questions


def column_summary(matrix) -> dict[str, list[float]]:
    """Per column of a [Q, d] matrix of effects: mean over questions, its standard error, and
    the mean absolute effect."""
    m = np.asarray(matrix, dtype=np.float64)
    return {"mean": m.mean(0).tolist(), "se": (m.std(0, ddof=1) / math.sqrt(len(m))).tolist(),
            "mean_abs": np.abs(m).mean(0).tolist()}


def compare_columns(matrix, columns: Sequence[int], n_random: int = 1000, seed: int = 0,
                    matched_on: np.ndarray | None = None, bins: int = 10) -> dict:
    """Do the listed columns matter more than columns picked at random?

    ``matrix`` is [Q, d], one effect per question and column (a change in margin from
    ``ablation_changes``, or a contribution from ``split_margin``). A column's effect is its mean
    absolute value over the questions; the listed columns' average effect is set against the
    same average for ``n_random`` random sets of as many columns. The signed mean is treated the
    same way. ``share_random_at_least`` and ``share_random_at_most`` are one-sided p-values that
    count the listed set itself, so they are never 0.

    An empty list and a matrix with NaN are refused: a comparison with NaN is never true, so the
    shares would come out too small and mean nothing. So is a column outside the matrix, because
    a negative index would quietly name another column.

    ``matched_on`` [d] (for example each column's standard deviation in the model's vectors)
    makes the random sets like the listed one in that respect: every listed column is replaced
    by a random column from the same one of ``bins`` equal-count bins. A column's effect grows
    with its spread, so without this any list of high-spread columns beats random sets.
    """
    m = np.asarray(matrix, dtype=np.float64)
    columns = sorted(set(int(j) for j in columns))
    if not columns or columns[0] < 0 or columns[-1] >= m.shape[1]:
        raise ValueError(f"columns must be a non-empty list of indices from 0 to {m.shape[1] - 1}, got {columns}")
    if not np.isfinite(m).all():
        raise ValueError("the matrix of effects holds NaN or infinite values")
    rng = np.random.default_rng(seed)
    if matched_on is None:
        draws = np.argsort(rng.random((n_random, m.shape[1])), axis=1)[:, : len(columns)]  # sets without repeats
    else:
        bin_of = np.searchsorted(np.quantile(matched_on, np.linspace(0, 1, bins + 1)[1:-1]), matched_on, side="right")
        draws = np.empty((n_random, len(columns)), dtype=int)
        for b in np.unique(bin_of[columns]):  # as many columns from each bin as the list has there, without repeats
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
    """Per-column effects among the questions each side wins. ``w`` is a ``components.label``:
    1 where ED wins (for a null label: the first model), -1 where cosine wins, 0 left out.

    ``difference`` is ED winners minus cosine winners with its standard error (unequal
    variances), and ``n_columns_beyond_1.96_se`` counts the columns where it is larger than
    that. The count is not a test on its own. A label made from a model's own outcome also
    separates that model's margins, and the parts of a split add up to the margin, so many
    columns differ with no method effect at all: null labels that compare the model with its
    other seed gave up to 127 of 768 columns for a split and 64 for an ablation, where 38 are
    expected. Read it beside the same count for a null label that involves the same model.
    Passing each question's ``margin`` [Q] fits it (with an intercept) out of every column first,
    over all questions, which removes that excess.
    """
    m = np.asarray(matrix, dtype=np.float64)
    if margin is not None:
        design = np.column_stack([np.ones(len(m)), np.asarray(margin, dtype=np.float64)])
        m = m - design @ np.linalg.lstsq(design, m, rcond=None)[0]
    a, b = m[w > 0], m[w < 0]
    if min(len(a), len(b)) < 2:  # for example a 0/1 label, which has no -1 side: every number below would be NaN
        raise ValueError(f"a label needs at least two questions on each side, got {len(a)} with 1 and {len(b)} with -1")
    diff, se = a.mean(0) - b.mean(0), np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))
    return {"n_ed_winners": len(a), "n_cos_winners": len(b),
            "ed_winners": {"mean": a.mean(0).tolist(), "mean_abs": np.abs(a).mean(0).tolist()},
            "cos_winners": {"mean": b.mean(0).tolist(), "mean_abs": np.abs(b).mean(0).tolist()},
            "difference": {"mean": diff.tolist(), "se": se.tolist()},
            "n_columns_beyond_1.96_se": int((np.abs(diff) > 1.96 * se).sum())}


# ----------------------------------------------------------------------------- which part is responsible


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    """Mean of a - b over questions with a 95% interval, mean +- 1.96 sd / sqrt(n): how much the
    difference would move with another sample of questions (as ``scripts/by_query_length.py``)."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    mean, half = float(d.mean()), 1.96 * float(d.std(ddof=1)) / math.sqrt(len(d))
    return {"mean": mean, "ci95": [mean - half, mean + half]}


def scoring_contrasts(scores: dict[str, np.ndarray]) -> dict:
    """One model scored three ways (``SCORINGS`` -> per-question NDCG@10). Both contrasts are
    within one set of weights, so neither carries any seed noise."""
    return {"ndcg10": {s: float(np.mean(scores[s])) for s in SCORINGS},
            "tokens": paired(scores["ed"], scores["centre"]),  # all tokens instead of their centre
            "distance": paired(scores["centre"], scores["cos"])}  # distance instead of angle


def decompose(ed_model: dict[str, np.ndarray], cos_model: dict[str, np.ndarray]) -> dict:
    """Split a matched pair's difference, ED with the ED-trained model minus cosine with the
    cosine-trained model, into three parts that add up to it question by question.

    Each argument maps a scoring in ``SCORINGS`` to per-question NDCG@10. The parts are
    ``tokens`` (ed - centre), ``distance`` (centre - cos) and ``weights`` (ED-trained minus
    cosine-trained model under one scoring). The split depends on which model the scoring is
    changed in, so both orders are given: in the ED model the weights are compared under
    cosine, in the cosine model under energy distance. ``weights`` lists the between-model
    part under all three scorings; unlike the other parts it differs from seed to seed.
    """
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
        orders[name]["max_abs_residual"] = float(np.abs(summed - total).max())  # 0 up to round-off
    return {"total": paired(ed_model["ed"], cos_model["cos"]),
            "weights": {s: paired(ed_model[s], cos_model[s]) for s in SCORINGS}, "orders": orders}
