"""Which vector components separate ED winners from cosine winners?

The groundwork for the analysis in ``docs/next_steps.md`` section 4:

* the matched pairs of models, and win/lose labels built from their per-question outcomes.
  Null labels (two models of the same method, or matched pairs added with cancelling signs)
  are built by the same code as the real ones;
* the z-transform of a query set's token matrix: every one of the 768 columns gets mean 0
  and standard deviation 1 over all tokens;
* per-question summaries of each z-scored column, the features the selection methods use.

A **component** or **column** is one of the 768 output dimensions of DistilBERT.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from torch import Tensor

from .data import ROOT, load_queries
from .encode import QueryCloud, embed_queries

BASE = "distilbert-base-uncased"  # untrained encoder: one coordinate system shared by every pair
RESULTS = ROOT / "results" / "components"
TIE = 1e-12  # two NDCG@10 values closer than this are a tie


# ----------------------------------------------------------------------------- models and labels


@dataclass(frozen=True)
class Run:
    """One trained model scored with the similarity it was trained with."""

    model: str  # folder under models/
    sim: str  # "ed" or "cos"
    max_seq_len: int

    @property
    def path(self) -> str:
        return str(ROOT / "models" / self.model)


def _runs(method: str, scale: int, length: int) -> dict[str, Run]:
    stem = f"{method}-lr2e-05-s{scale}" + ("" if length == 128 else f"-L{length}")
    key = f"{method}{length}" + ("" if scale == 100 else f"x{scale}")
    return {f"{key}-s42": Run(stem, method, length), f"{key}-s43": Run(f"{stem}-seed43", method, length)}


RUNS: dict[str, Run] = {
    **_runs("ed", 100, 128), **_runs("cos", 100, 128), **_runs("ed", 100, 512), **_runs("cos", 100, 512),
    **_runs("ed", 20, 512), **_runs("cos", 20, 512),
    "cos128-s42-titan": Run("cos-lr2e-05-s100-titan", "cos", 128),  # seed 42 retrained on the other GPU model
}

# name -> (a, b). A question's difference is outcome(a) - outcome(b); "a wins" is label 1.
PAIRS: dict[str, tuple[str, str]] = {
    # Matched pairs: ED against cosine with the same seed, token limit and loss scale.
    "L128-s42": ("ed128-s42", "cos128-s42"),
    "L128-s43": ("ed128-s43", "cos128-s43"),
    "L512-s42": ("ed512-s42", "cos512-s42"),
    "L512-s43": ("ed512-s43", "cos512-s43"),
    "x20-L512-s42": ("ed512x20-s42", "cos512x20-s42"),
    "x20-L512-s43": ("ed512x20-s43", "cos512x20-s43"),
    # Same-method pairs, where no difference in method exists.
    "cos128-seeds": ("cos128-s42", "cos128-s43"),
    "ed128-seeds": ("ed128-s42", "ed128-s43"),
    "cos512-seeds": ("cos512-s42", "cos512-s43"),
    "ed512-seeds": ("ed512-s42", "ed512-s43"),
    "cos128-gpus": ("cos128-s42", "cos128-s42-titan"),
    "cos512x20-seeds": ("cos512x20-s42", "cos512x20-s43"),
    "ed512x20-seeds": ("ed512x20-s42", "ed512x20-s43"),
}

SCALE100 = ("L128-s42", "L128-s43", "L512-s42", "L512-s43")
SCALE20 = ("x20-L512-s42", "x20-L512-s43")
SEEDS100 = ("cos128-seeds", "ed128-seeds", "cos512-seeds", "ed512-seeds")
SEEDS20 = ("cos512x20-seeds", "ed512x20-seeds")


@dataclass(frozen=True)
class Label:
    """A win/lose label over questions: the sign of the mean of signed pair differences.

    ``terms`` are (sign, pair name). A real label adds matched pairs with sign +1. A null
    label is made the same way from pairs with no method difference, or from the matched
    pairs with signs that cancel the method effect and keep the noise.
    ``consistent`` replaces the sign of the mean by a stricter rule, see ``winners``.
    """

    terms: tuple[tuple[int, str], ...]
    null: bool = False
    consistent: bool = False


def _label(pairs, signs=None, **kw) -> Label:
    return Label(tuple(zip(signs or [1] * len(pairs), pairs)), **kw)


LABELS: dict[str, Label] = {
    # Loss scale 100: four matched pairs.
    "pooled": _label(SCALE100),
    "consistent": _label(SCALE100, consistent=True),
    **{p: _label([p]) for p in SCALE100},
    # Two halves that share no model, to see whether a result carries over to other models.
    "half-A": _label(["L128-s42", "L512-s43"]),
    "half-B": _label(["L128-s43", "L512-s42"]),
    # Nulls from the same eight models. "flip" labels add the four matched pairs with signs
    # that cancel the method effect: seed 42 against seed 43, and the remaining balanced pattern.
    "null-seeds-pooled": _label(SEEDS100, null=True),
    "null-seeds-half-A": _label(["cos128-seeds", "ed512-seeds"], null=True),
    "null-seeds-half-B": _label(["ed128-seeds", "cos512-seeds"], null=True),
    "null-flip-seed": _label(SCALE100, [1, -1, 1, -1], null=True),
    "null-flip-cross": _label(SCALE100, [1, -1, -1, 1], null=True),
    **{f"null-{p}": _label([p], null=True) for p in (*SEEDS100, "cos128-gpus")},
    # Not a null: does ED's advantage on a question depend on the token limit? Kept as a diagnostic.
    "flip-length": _label(SCALE100, [1, 1, -1, -1]),
    # Loss scale 20: two matched pairs.
    "x20-pooled": _label(SCALE20),
    **{p: _label([p]) for p in SCALE20},
    "x20-null-seeds-pooled": _label(SEEDS20, null=True),
    "x20-null-flip-seed": _label(SCALE20, [1, -1], null=True),
    **{f"null-{p}": _label([p], null=True) for p in SEEDS20},
    # The two 128-token pairs alone: the models that were also evaluated out of domain on FEVER.
    "L128-pooled": _label(SCALE100[:2]),
    "L128-null-seeds-pooled": _label(SEEDS100[:2], null=True),
    "L128-null-flip-seed": _label(SCALE100[:2], [1, -1], null=True),
}

# Where each query set's per-question outcomes are stored: (NDCG@10 folder, gold-rank folder).
_OUTCOME_DIRS = {
    "test": (ROOT / "results" / "full", RESULTS / "full"),
    "dev": (RESULTS / "full-dev", RESULTS / "full-dev"),
    "fever-test": (ROOT / "results" / "fever", None),
}


@lru_cache(maxsize=None)
def outcomes(run: str, queries: str = "test", outcome: str = "ndcg10") -> dict[str, float]:
    """Per-question outcome of one run, higher is better.

    ``ndcg10`` is NDCG@10 against the full corpus. ``log2rank`` is minus the mean log2 rank of
    the relevant passages in the full corpus, which separates questions that NDCG@10 ties.
    """
    r = RUNS[run]
    ndcg_dir, rank_dir = _OUTCOME_DIRS[queries]
    if outcome == "ndcg10":
        return json.loads((ndcg_dir / r.model / f"{r.sim}_per_query_ndcg10.json").read_text())
    ranks = json.loads((rank_dir / r.model / f"{r.sim}_gold_ranks.json").read_text())
    return {q: -sum(math.log2(x) for x in g.values()) / len(g) for q, g in ranks.items()}


def pair_delta(pair: str, query_ids: list[str], queries: str = "test", outcome: str = "ndcg10") -> np.ndarray:
    """outcome(a) - outcome(b) for every question, [Q] float64."""
    a, b = (outcomes(r, queries, outcome) for r in PAIRS[pair])
    return np.array([a[q] - b[q] for q in query_ids])


def label_deltas(name: str, query_ids: list[str], queries: str = "test", outcome: str = "ndcg10") -> np.ndarray:
    """The signed pair differences behind a label, [terms, Q]."""
    return np.stack([sign * pair_delta(pair, query_ids, queries, outcome) for sign, pair in LABELS[name].terms])


def winners(deltas: np.ndarray, consistent: bool = False) -> np.ndarray:
    """Label per question from signed pair differences [terms, Q]: 1 = a wins, -1 = b wins, 0 = left out.

    Default: the sign of the mean difference, ties left out. ``consistent``: a method must win
    in at least three quarters of the terms and lose in none.
    """
    deltas = np.atleast_2d(deltas)
    if consistent:
        wins, losses = (deltas > TIE).sum(0), (deltas < -TIE).sum(0)
        need = math.ceil(0.75 * len(deltas))
        return np.where((wins >= need) & (losses == 0), 1, np.where((losses >= need) & (wins == 0), -1, 0)).astype(np.int8)
    mean = deltas.mean(0)
    return np.where(mean > TIE, 1, np.where(mean < -TIE, -1, 0)).astype(np.int8)


def label(name: str, query_ids: list[str], queries: str = "test", outcome: str = "ndcg10") -> np.ndarray:
    """A named label for every question: 1, -1, or 0 for questions it leaves out. Real and null
    labels all come through here."""
    return winners(label_deltas(name, query_ids, queries, outcome), LABELS[name].consistent)


def agreement(w1: np.ndarray, w2: np.ndarray) -> dict[str, float]:
    """How often two labels name the same winner, over questions that neither leaves out."""
    both = (w1 != 0) & (w2 != 0)
    a, b = w1[both] > 0, w2[both] > 0
    same = float(np.mean(a == b))
    chance = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return {"n": int(both.sum()), "same": same, "kappa": float((same - chance) / (1 - chance))}


def ceiling(same: float) -> float:
    """Best possible accuracy against one noisy label, from the agreement of two such labels.

    If each label independently matches a question's true preference with probability p, two
    labels agree with probability p^2 + (1-p)^2. Solved for p.
    """
    return (1 + math.sqrt(max(2 * same - 1, 0.0))) / 2


# ----------------------------------------------------------------------------- z-transform


def cloud(encoder: str, queries: str = "test") -> tuple[list[str], QueryCloud]:
    """Cached token vectors of a query set. ``encoder`` is ``BASE`` or a key of ``RUNS``."""
    if encoder == BASE:
        return embed_queries(BASE, queries)
    return embed_queries(RUNS[encoder].path, queries, max_seq_len=RUNS[encoder].max_seq_len)


def inner_tokens(lengths: Tensor) -> Tensor:
    """Bool mask over a cloud's tokens that drops each question's first and last: [CLS] and [SEP]."""
    keep = torch.ones(int(lengths.sum()), dtype=torch.bool)
    ends = torch.cumsum(lengths, 0)
    keep[ends - lengths] = False
    keep[ends - 1] = False
    return keep


def without_special(q: QueryCloud) -> QueryCloud:
    return QueryCloud(q.flat[inner_tokens(q.lengths)], q.lengths - 2)


def token_stats(q: QueryCloud, per_question: bool = False, block: int = 200_000) -> tuple[Tensor, Tensor]:
    """Mean and standard deviation of every column over a query set's tokens, float64 [d] each.

    By default every token counts once, so long questions weigh more. ``per_question`` gives
    every question the same total weight.
    """
    weights = torch.repeat_interleave(1.0 / q.lengths.double(), q.lengths) if per_question else None
    total, s1, s2 = 0.0, 0.0, 0.0
    for start in range(0, len(q.flat), block):  # blocks keep the float64 copy small
        x = q.flat[start : start + block].double()
        w = torch.ones(len(x), 1, dtype=torch.float64) if weights is None else weights[start : start + block, None]
        total, s1, s2 = total + w.sum(), s1 + (w * x).sum(0), s2 + (w * x * x).sum(0)
    mu = s1 / total
    return mu, (s2 / total - mu**2).clamp_min(0).sqrt()


SUMMARIES = ("mean", "std", "max", "min", "tail")  # tail: share of a question's tokens beyond +-2


def summaries(q: QueryCloud, mu: Tensor, sd: Tensor, block: int = 4096, basis: Tensor | None = None) -> Tensor:
    """Per-question summaries of every z-scored column, float32 [5, Q, d] in ``SUMMARIES`` order.

    The mean is all that cosine sees of a question; the standard deviation is the first thing
    energy distance sees beyond it; maximum, minimum and tail share look for outlier tokens.
    ``basis`` [d, r] float64 replaces the columns by r directions of the z-scored space (for
    example principal components scaled to unit variance); the summaries are then of those.
    """
    n_q, d = len(q), q.flat.shape[1] if basis is None else basis.shape[1]
    out = torch.empty(len(SUMMARIES), n_q, d)
    offsets = q.offsets()
    for start in range(0, n_q, block):  # blocks of questions keep the float64 copy small
        lengths = q.lengths[start : start + block]
        first = int(offsets[start])
        z = (q.flat[first : first + int(lengths.sum())].double() - mu) / sd
        if basis is not None:
            z = z @ basis
        seg = torch.repeat_interleave(torch.arange(len(lengths)), lengths)
        rows = seg[:, None].expand(-1, d)
        n = lengths.double()[:, None]
        zero = torch.zeros(len(lengths), d, dtype=torch.float64)
        mean = zero.index_add(0, seg, z) / n
        var = zero.index_add(0, seg, z * z) / n - mean**2
        sl = slice(start, start + len(lengths))
        out[0, sl], out[1, sl] = mean, var.clamp_min(0).sqrt()
        out[2, sl] = zero.scatter_reduce(0, rows, z, "amax", include_self=False)
        out[3, sl] = zero.scatter_reduce(0, rows, z, "amin", include_self=False)
        out[4, sl] = zero.index_add(0, seg, (z.abs() > 2).double()) / n
    return out


def feature_matrix(s: Tensor) -> np.ndarray:
    """[5, Q, d] summaries -> [Q, 5d] features. Feature ``k * d + j`` is summary k of column j."""
    return s.permute(1, 0, 2).reshape(s.shape[1], -1).numpy()


def feature_names(d: int = 768) -> list[str]:
    return [f"{name}:{j}" for name in SUMMARIES for j in range(d)]


def features(encoder: str, queries: str = "test", stats: tuple[Tensor, Tensor] | None = None,
             special: bool = True, per_question: bool = False, basis: Tensor | None = None):
    """Features of a cached query set: (query ids, [Q, 5d] matrix, token counts, (mu, sd)).

    ``stats`` are the z-transform's mean and standard deviation. If omitted they are taken
    from this query set itself; pass the saved ones to treat new questions exactly as the
    old ones. ``special=False`` leaves [CLS] and [SEP] out of statistics and summaries.
    ``basis`` is passed on to ``summaries``.
    """
    ids, q = cloud(encoder, queries)
    n_tokens = q.lengths.numpy().copy()
    if not special:
        q = without_special(q)
    if stats is None:
        stats = token_stats(q, per_question)
    return ids, feature_matrix(summaries(q, *stats, basis=basis)), n_tokens, stats


def covariates(query_ids: list[str], n_tokens: np.ndarray, dataset: str = "hotpotqa") -> dict[str, np.ndarray]:
    """What a column might merely stand in for: tokens (with [CLS] and [SEP]), words, and
    word pieces per word, which is high when rare words and names are split up."""
    text = load_queries(dataset)
    n_words = np.array([len(text[q].split()) for q in query_ids], dtype=np.float64)
    n_tokens = n_tokens.astype(np.float64)
    return {"n_tokens": n_tokens, "n_words": n_words, "tokens_per_word": (n_tokens - 2) / n_words}


def question_properties(queries: str = "test") -> tuple[np.ndarray, list[str]]:
    """Plain properties of every question in a HotpotQA set, ([Q, k] float64, names), rows in query order.

    Counts of words, tokens and named entities; the share of a question's word pieces that
    are names, nouns, function words, pieces of a split word and so on; how rare its word
    pieces are; its question word and whether it is a comparison question. They test directly
    what kind of question each method wins on, and are what a column might merely stand in for.
    Built from the tagged token table of ``interpret.token_table`` (spaCy tags, cached).
    """
    from .interpret import QUESTION_WORDS, token_table  # interpret imports this module

    tokens, questions = token_table(queries)
    tokens = tokens[~tokens["special"]]
    by_question = tokens.groupby("question", sort=True)
    n = by_question.size().to_numpy(dtype=np.float64)
    out = {"words": questions["n_words"].to_numpy(dtype=np.float64), "word pieces": n,
           "word pieces per word": n / questions["n_words"].to_numpy()}
    out |= {"named entities": questions["n_entities"].to_numpy(dtype=np.float64)}
    out |= {f"entities: {c[2:]}": questions[c].to_numpy(dtype=np.float64) for c in questions.columns
            if c.startswith("n_") and c[2:].isupper()}
    flags = {"in a named entity": tokens["entity"] != "", "capitalised": tokens["capitalised"],
             "function words": tokens["stop"], "punctuation": tokens["punctuation"], "numbers": tokens["number"],
             "pieces continuing a split word": tokens["continuation"],
             **{f"part of speech {pos}": tokens["pos"] == pos for pos in ("PROPN", "NOUN", "VERB", "ADJ", "ADP", "DET", "AUX", "PRON")}}
    for name, flag in flags.items():
        out[f"share of pieces: {name}"] = flag.groupby(tokens["question"], sort=True).mean().to_numpy(dtype=np.float64)
    out["pieces in a named entity"] = (tokens["entity"] != "").groupby(tokens["question"], sort=True).sum().to_numpy(dtype=np.float64)
    out["pieces continuing a split word"] = by_question["continuation"].sum().to_numpy(dtype=np.float64)
    out["mean rarity of pieces"] = by_question["rarity"].mean().to_numpy()
    out["rarest piece"] = by_question["rarity"].max().to_numpy()
    out["comparison question"] = (questions["type"] == "comparison").to_numpy(dtype=np.float64)
    word = questions["question_word"].to_numpy()
    out |= {f"question word: {w}": (word == w).astype(np.float64) for w in ("what", "which", "who", "when", "where", "how")}
    out["question word: other or none"] = (~np.isin(word, ("what", "which", "who", "when", "where", "how"))).astype(np.float64)
    assert len(n) == len(questions) and set(QUESTION_WORDS) >= {"what", "which", "who", "when", "where", "how"}
    return np.stack(list(out.values()), 1), list(out)


def singular_features(q: QueryCloud, mu: Tensor, sd: Tensor, k: int = 6) -> tuple[np.ndarray, list[str]]:
    """Features for the first suggestion: the singular values of each question's z-scored
    token matrix. Returns ([Q, 2k + 2], names): the k largest values, their shares of the
    squared total, the total, and the effective rank (exponential of the spectrum's entropy).
    """
    out = np.zeros((len(q), 2 * k + 2))
    for i, x in enumerate(q.clouds()):
        s = torch.linalg.svdvals((x.double() - mu) / sd)
        energy = s**2 / (s**2).sum()
        top = min(k, len(s))
        out[i, :top], out[i, k : k + top] = s[:top], energy[:top]
        out[i, 2 * k] = (s**2).sum().sqrt()
        out[i, 2 * k + 1] = torch.exp(-(energy * energy.clamp_min(1e-300).log()).sum())
    names = [f"sv{j + 1}" for j in range(k)] + [f"sv{j + 1}_share" for j in range(k)] + ["frobenius", "effective_rank"]
    return out, names


def benjamini_hochberg(p: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Bool mask of the p-values that pass at false discovery rate ``q``."""
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(p)
    passed = p[order] <= q * np.arange(1, len(p) + 1) / len(p)
    keep = np.zeros(len(p), dtype=bool)
    if passed.any():
        keep[order[: np.nonzero(passed)[0].max() + 1]] = True
    return keep
