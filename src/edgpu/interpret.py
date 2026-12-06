"""What is a column sensitive to, in words? Stage 4 of the component analysis
(``docs/next_steps.md`` section 4).

A **direction** is a vector of 768 weights over the z-scored columns. One column is the
one-hot case, so single columns, a classifier's direction and rotated axes (``pca_basis``,
``ica_basis``) all go through the same code. For every direction ``cards`` collects an
evidence card:

1. the tokens with the highest and lowest values, shown in their questions;
2. the word pieces with the highest and lowest average value;
3. probes: how well the value detects each property of a token (part of speech, entity
   type, capitalisation, position, ...);
4. the same for properties of a whole question (length, entities, bridge or comparison,
   ...) against the five per-question summaries that the selection methods use;
5. a tested description: the rule that best predicts the value on a random half of the
   questions is scored on the other half, with a verdict from thresholds fixed in advance.

Most columns of a contextual encoder detect something. With [CLS] and [SEP] counted, the rule
test calls 552 of the 768 columns of untrained DistilBERT clear and none without meaning,
half of them through those two tokens. A verdict is therefore read against all columns:
``probe_all`` runs the probes and the rule test for every column, and a card built with that
result as its ``reference`` says what share of the columns detect the same rule at least as
well. That share is not a false-positive rate either: the rule is the one this column is best
at, so the share is below 5% for 30% of the untrained columns themselves (and below 1% for
8%). Judge a column's share against the shares of the other columns, which the same table gives.

No win/lose label is used anywhere in this module, so the dev and train questions are used
freely. Token properties come from spaCy tags of the original question text, matched to word
pieces by character position.
"""

from __future__ import annotations

import math
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from torch import Tensor
from transformers import AutoTokenizer

from . import components as C
from .data import CACHE, load_queries, query_set
from .encode import QueryCloud, _cache_tag

SETS = ("test", "dev", "train")  # the HotpotQA question sets whose token vectors are cached
QUESTION_WORDS = ("what", "which", "who", "whom", "whose", "when", "where", "why", "how")
QUESTION_ENTITIES = ("PERSON", "ORG", "GPE", "DATE", "NORP", "WORK_OF_ART", "ORDINAL", "CARDINAL")  # the frequent ones
ORIGINAL = "hotpotqa/hotpot_qa@1908d6afbbead072334abe2965f91bd2709910ab"  # the original release on the Hub, pinned

CLEAR, PARTIAL = 0.80, 0.65  # a rule's held-out AUC (or 1 - AUC) for each verdict; fixed before any column was looked at
MIN_SHARE = 0.01  # a candidate rule must hold, and fail, for this share of the tokens in each half (see ``rule_test``)
MIN_PIECE = 20  # a word piece's mean is shown if the piece occurs at least this often
TOP = 30  # examples shown at each end


# ----------------------------------------------------------------------------- properties of tokens and questions


def question_types() -> pd.DataFrame:
    """``type`` (bridge, comparison) and ``level`` (easy, medium, hard) of every question, indexed by id.

    BEIR kept the ids of the original HotpotQA release but dropped these two fields. They are
    read from the original once (this needs the network: unset ``HF_HUB_OFFLINE``) and kept
    under ``cache/``.
    """
    path = CACHE / "hotpotqa_types.parquet"
    if not path.exists():
        files = ("train-00000-of-00002", "train-00001-of-00002", "validation-00000-of-00001")
        parts = [pd.read_parquet(f"hf://datasets/{ORIGINAL}/distractor/{f}.parquet", columns=["id", "type", "level"])
                 for f in files]
        _write(pd.concat(parts).set_index("id"), path)
    return pd.read_parquet(path)


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path.with_suffix(".tmp"))
    path.with_suffix(".tmp").rename(path)  # a table only counts once it is completely written


@lru_cache(maxsize=None)
def _tokenizer():
    return AutoTokenizer.from_pretrained(C.BASE)


def _is_punctuation(char: str) -> bool:
    """BERT's own rule, which decides where its tokenizer splits: ASCII symbols and Unicode punctuation."""
    code = ord(char)
    ascii_symbol = 33 <= code <= 47 or 58 <= code <= 64 or 91 <= code <= 96 or 123 <= code <= 126
    return ascii_symbol or unicodedata.category(char).startswith("P")


def _spelling(tokenizer) -> dict[str, np.ndarray]:
    """What a word piece is by its spelling alone, one entry per vocabulary id."""
    pieces = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))
    bare = [p.removeprefix("##") for p in pieces]
    return {
        "continuation": np.array([p.startswith("##") for p in pieces]),
        "special": np.isin(np.arange(len(pieces)), [tokenizer.cls_token_id, tokenizer.sep_token_id]),
        "punctuation": np.array([bool(b) and all(map(_is_punctuation, b)) for b in bare]),
        "digit": np.array([any(c.isdigit() for c in b) for b in bare]),
        "question_word": np.isin(pieces, QUESTION_WORDS),
    }


def tag(texts: list[str], tokenizer, nlp, counts: np.ndarray, max_seq_len: int = 128,
        n_process: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Properties of every word piece and of every question: (token table, question table).

    The token table has one row per word piece, questions back to back in the order of
    ``texts``, [CLS] and [SEP] included, exactly as the encoder sees them. spaCy tags the
    original text; a word piece takes the tags of the spaCy token that contains its first
    character. ``counts`` [vocabulary] is how often each word piece occurs in the collection;
    rarity is minus the log of its share.
    """
    enc = tokenizer(texts, truncation=True, max_length=max_seq_len, return_offsets_mapping=True)
    lengths = np.array([len(ids) for ids in enc["input_ids"]])
    piece = np.concatenate(enc["input_ids"])
    start, end = np.concatenate(enc["offset_mapping"]).T
    question = np.repeat(np.arange(len(texts)), lengths)
    spelling = {name: flags[piece] for name, flags in _spelling(tokenizer).items()}
    special = spelling["special"]

    # spaCy's tokens, flat over all questions, and its entities per question.
    words, entities = [], []
    for i, doc in enumerate(nlp.pipe(texts, batch_size=256, n_process=n_process)):
        words += [(i, t.idx, t.idx + len(t), t.pos_, t.ent_type_, t.is_stop, t.like_num) for t in doc]
        entities.append([e.label_ for e in doc.ents])
    w = pd.DataFrame(words, columns=["question", "start", "end", "pos", "entity", "stop", "like_num"])

    # The spaCy token under each word piece's first character: the last one that starts at or
    # before it in the same question, if it also reaches that far.
    stride = max(map(len, texts)) + 1
    w_question, w_start, w_end = (w[c].to_numpy() for c in ("question", "start", "end"))
    owner = np.searchsorted(w_question * stride + w_start, question * stride + start, side="right") - 1
    found = ~special & (owner >= 0) & (w_question[owner] == question) & (start < w_end[owner])
    owned = lambda column, missing: np.where(found, w[column].to_numpy()[owner], missing)

    # A word is capitalised if its first character is upper case; later pieces of the word inherit it.
    first = np.flatnonzero(~spelling["continuation"])
    word_start = start[first[np.searchsorted(first, np.arange(len(piece)), side="right") - 1]]
    capitalised = np.array([texts[q][s : s + 1].isupper() for q, s in zip(question, word_start)]) & ~special

    position = np.arange(len(piece)) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    tokens = pd.DataFrame({
        "question": question.astype(np.int32), "position": position.astype(np.int16), "piece": piece.astype(np.int32),
        "start": start.astype(np.int32), "end": end.astype(np.int32),
        "pos": pd.Categorical(owned("pos", "")), "entity": pd.Categorical(owned("entity", "")),
        "capitalised": capitalised, "stop": owned("stop", False).astype(bool) & ~spelling["punctuation"],
        "punctuation": spelling["punctuation"],
        "number": spelling["digit"] | (owned("like_num", False).astype(bool) & ~spelling["punctuation"]),
        "question_word": spelling["question_word"], "continuation": spelling["continuation"], "special": special,
        "rarity": -np.log(counts[piece] / counts.sum()).astype(np.float32),
    })

    asked = pd.Series(np.array(tokenizer.convert_ids_to_tokens(piece.tolist()))[spelling["question_word"]],
                      index=question[spelling["question_word"]])
    questions = pd.DataFrame({
        "n_tokens": lengths, "n_words": [len(t.split()) for t in texts], "n_entities": [len(e) for e in entities],
        **{f"n_{kind}": [e.count(kind) for e in entities] for kind in QUESTION_ENTITIES},
        "question_word": asked.groupby(level=0).first().reindex(range(len(texts)), fill_value="none").to_numpy(),
    })
    return tokens, questions


def token_table(queries: str, max_seq_len: int = 128, n_process: int = 8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``tag`` for a HotpotQA question set (``test``, ``dev``, ``train``), computed once and kept under
    ``cache/components/``. The question table is indexed by question id and also holds ``type`` and ``level``."""
    paths = [CACHE / "components" / f"{kind}__{queries}__L{max_seq_len}.parquet" for kind in ("tokens", "questions")]
    if not all(p.exists() for p in paths):
        import spacy  # optional dependency (the ``analysis`` group), needed only to build the table

        text, ids, tokenizer = load_queries(), query_set(queries)[0], _tokenizer()
        counts = np.bincount(np.concatenate(tokenizer(list(text.values()))["input_ids"]), minlength=len(tokenizer))
        tokens, questions = tag([text[q] for q in ids], tokenizer, spacy.load("en_core_web_sm"), counts, max_seq_len,
                                n_process)
        questions.index = pd.Index(ids, name="id")
        for table, path in zip((tokens, questions.join(question_types())), paths):
            _write(table, path)
    return pd.read_parquet(paths[0]), pd.read_parquet(paths[1])


def question_mix(questions: pd.DataFrame) -> dict[str, dict]:
    """How many questions of each type and level every question set holds, from a question table with
    a ``set`` column. BEIR's test questions are the original dev set, which is all ``hard``; its dev and
    train questions come from the original train set, so level is tied to the set and must be read within one."""
    key = lambda k: " / ".join(k) if isinstance(k, tuple) else k
    count = lambda t, by: {key(k): int(n) for k, n in t.groupby(by).size().items()}
    return {name: {"questions": len(t), "type": count(t, "type"), "level": count(t, "level"),
                   "type_by_level": count(t, ["type", "level"])}
            for name, t in questions.groupby("set", sort=False)}


# ----------------------------------------------------------------------------- the tokens of an encoder


@dataclass
class Tokens:
    """Every token of an encoder's cached question sets: vectors, properties, and its question."""

    encoder: str
    max_seq_len: int  # the token limit the vectors were encoded with
    sets: tuple[str, ...]
    special: bool  # False: [CLS] and [SEP] are left out everywhere
    clouds: list[QueryCloud]  # one per set
    stats: tuple[Tensor, Tensor]  # the z-transform: mean and standard deviation over the test questions' tokens
    table: pd.DataFrame  # one row per token, sets back to back; ``question`` is a row of ``questions``
    questions: pd.DataFrame  # one row per question, indexed by id, with its ``set`` and ``text``
    vocabulary: list[str]  # word piece id -> word piece

    def z(self, basis: Tensor, block: int = 200_000) -> np.ndarray:
        """Value of every token along the directions in ``basis`` [768, k]: [T, k] float64."""
        mu, sd = self.stats
        basis = _directions(basis, len(mu))
        used = (basis != 0).any(1)  # single columns need those columns of the vectors, not all 768
        out = [((q.flat[i : i + block][:, used].double() - mu[used]) / sd[used]) @ basis[used]
               for q in self.clouds for i in range(0, len(q.flat), block)]  # blocks keep the float64 copy small
        return torch.cat(out).numpy()


def token_limit(encoder: str) -> int:
    return 128 if encoder == C.BASE else C.RUNS[encoder].max_seq_len


def load_tokens(encoder: str, sets: tuple[str, ...] | None = None, special: bool = True) -> Tokens:
    """Cached token vectors of ``encoder`` (``C.BASE`` or a key of ``C.RUNS``) with their property tables.

    ``sets=None`` takes every set of ``SETS`` that is cached for this encoder. The test questions
    are always included because the z-transform is theirs, as in ``components.features``.
    """
    clouds, tables, questions, text = [], [], [], load_queries()
    for name in sets or SETS:
        try:
            ids, cloud = C.cloud(encoder, name)
        except FileNotFoundError:
            if sets is None and name != "test":
                continue
            raise
        table, q = token_table(name, token_limit(encoder))
        if list(q.index) != ids or not np.array_equal(q["n_tokens"], cloud.lengths):
            raise ValueError(f"the property table of {name} does not match the cached vectors of {encoder}")
        if not special:
            cloud, table = C.without_special(cloud), table[~table["special"].to_numpy()]
        if len(table) != len(cloud.flat):  # "[SEP]" written out inside a question is a special token too
            raise ValueError(f"{name}: {len(table):,} rows of properties for {len(cloud.flat):,} token vectors")
        table = table.assign(question=table["question"] + sum(map(len, questions)))
        clouds.append(cloud), tables.append(table)
        questions.append(q.assign(set=name, text=[text[i] for i in ids]))
    names = tuple(q["set"].iloc[0] for q in questions)
    if names[0] != "test":
        raise ValueError("the test questions must come first: the z-transform is theirs")
    table = pd.concat(tables, ignore_index=True)
    # Where a token stands among the tokens kept, from 0 (first) to 1 (last).
    lengths = torch.cat([q.lengths for q in clouds]).numpy()
    rank = np.arange(len(table)) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    table["relative_position"] = rank / np.maximum(np.repeat(lengths, lengths) - 1, 1)
    vocabulary = _tokenizer().convert_ids_to_tokens(list(range(len(_tokenizer()))))
    return Tokens(encoder, token_limit(encoder), names, special, clouds, C.token_stats(clouds[0]), table,
                  pd.concat(questions), vocabulary)


def one_hot(columns: list[int], d: int = 768) -> Tensor:
    """Single columns written as directions, [d, len(columns)]."""
    return torch.eye(d, dtype=torch.float64)[:, columns]


def _directions(basis: Tensor, d: int) -> Tensor:
    """``basis`` as [d, k] float64. One direction may be a plain vector of d weights. Anything else is
    refused: reshaping, say, directions given as rows would scramble their weights without a sign of it."""
    basis = basis.double()
    if basis.ndim == 1:
        basis = basis[:, None]
    if basis.ndim != 2 or basis.shape[0] != d:
        raise ValueError(f"directions must be [{d}, k], one column per direction; got {list(basis.shape)}")
    return basis


# ----------------------------------------------------------------------------- rules and probes


@dataclass
class Rules:
    """Yes/no properties of the same n items: ``matrix`` [n, R] holds 1 where rule r is true."""

    names: list[str]
    matrix: sparse.csr_matrix

    @classmethod
    def from_flags(cls, flags: dict[str, np.ndarray]) -> "Rules":
        """From {name: [n] bool}."""
        return cls(list(flags), sparse.csr_matrix(np.column_stack(list(flags.values())).astype(np.float64)))

    @property
    def share(self) -> np.ndarray:
        return np.asarray(self.matrix.mean(0)).ravel()


def token_properties(table: pd.DataFrame) -> tuple[Rules, dict[str, np.ndarray]]:
    """What the probes ask of a token: (yes/no properties, continuous properties).

    Part of speech and entity type are one against the rest; a type no token has is left out.
    """
    column = lambda name: table[name].to_numpy()
    flags = {f"pos:{p}": column("pos") == p for p in sorted(set(table["pos"]) - {""})}
    flags["entity"] = column("entity") != ""
    flags |= {f"entity:{e}": column("entity") == e for e in sorted(set(table["entity"]) - {""})}
    flags |= {"capitalised": column("capitalised"), "function word": column("stop"),
              "punctuation": column("punctuation"), "number": column("number"), "question word": column("question_word"),
              "continuation piece": column("continuation"), "special token": column("special")}
    flags = {name: f for name, f in flags.items() if f.any()}
    return Rules.from_flags(flags), {"relative position": column("relative_position"), "rarity": column("rarity")}


def candidate_rules(table: pd.DataFrame, min_share: float = MIN_SHARE) -> Rules:
    """The descriptions that ``rule_test`` may choose from.

    Every yes/no token property; position and rarity cut at fixed points so that they can be
    rules too; and every pair of those joined by "and", where the pair holds for at least
    ``min_share`` of the tokens and is not simply one of its two parts.
    """
    single, continuous = token_properties(table)
    position, rarity = continuous["relative position"], continuous["rarity"]
    cuts = Rules.from_flags({"first third of the question": position < 1 / 3,
                             "last third of the question": position > 2 / 3,
                             "rare word piece": rarity > np.median(rarity)})
    names, m = single.names + cuts.names, sparse.hstack([single.matrix, cuts.matrix]).tocsc()
    count = np.asarray(m.sum(0)).ravel()
    both = (m.T @ m).toarray()
    pairs = [(a, b) for a in range(len(names)) for b in range(a + 1, len(names))
             if min_share * len(table) <= both[a, b] < min(count[a], count[b])]
    joined = [m[:, [a]].multiply(m[:, [b]]) for a, b in pairs]
    return Rules(names + [f"{names[a]} & {names[b]}" for a, b in pairs], sparse.hstack([m, *joined]).tocsr())


def question_properties(questions: pd.DataFrame) -> tuple[Rules, dict[str, np.ndarray]]:
    """What the probes ask of a whole question: (yes/no properties, continuous properties)."""
    word, kind, level = (questions[c].to_numpy() for c in ("question_word", "type", "level"))
    flags = {f"question word: {w}": word == w for w in (*QUESTION_WORDS, "none")}
    flags["type: comparison"] = kind == "comparison"
    flags |= {f"level: {v}": level == v for v in ("easy", "medium", "hard")}
    counts = ["n_tokens", "n_words", "n_entities", *(f"n_{e}" for e in QUESTION_ENTITIES)]
    return Rules.from_flags(flags), {c: questions[c].to_numpy(dtype=np.float64) for c in counts}


def ranks(x: np.ndarray, n_jobs: int = 8) -> np.ndarray:
    """Rank of every value within its column, 1 for the smallest, equal values sharing their mean
    rank. [n, k] -> [n, k] float64. Undefined values are refused: sorting would hand each NaN a rank
    of its own, and every AUC built on those ranks would be an arbitrary number that looks like a result."""
    if np.isnan(x).any():
        raise ValueError("cannot rank undefined values (NaN), for example of a column or direction that is constant")

    def one(col: np.ndarray) -> np.ndarray:
        order = np.argsort(col)
        s = col[order]
        new = np.r_[True, s[1:] != s[:-1]]  # where each run of equal values starts
        out = np.empty(len(s))
        if new.all():
            out[order] = np.arange(1, len(s) + 1)
        else:
            first = np.flatnonzero(new)
            stop = np.r_[first[1:], len(s)]
            out[order] = np.repeat((first + stop + 1) / 2, stop - first)
        return out

    with ThreadPoolExecutor(n_jobs) as pool:  # sorting releases the interpreter lock
        return np.stack(list(pool.map(one, np.ascontiguousarray(x.T))), axis=1)


def _auc(rank: np.ndarray, matrix: sparse.spmatrix) -> np.ndarray:
    """Mann-Whitney AUC from ranks [n, k] and rules [n, R]: [R, k]. NaN where a rule is never or always true."""
    n = len(rank)
    n_true = np.asarray(matrix.sum(0)).reshape(-1, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (matrix.T @ rank - n_true * (n_true + 1) / 2) / (n_true * (n - n_true))


def _correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson correlation of every column of a [n, p] with every column of b [n, k]: [p, k]."""
    a, b = a - a.mean(0), b - b.mean(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a.T @ b) / np.sqrt((a * a).sum(0)[:, None] * (b * b).sum(0)[None, :])


def probes(z: np.ndarray, rules: Rules, continuous: dict[str, np.ndarray],
           n_jobs: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """How well each column of ``z`` [n, k] detects each property: (AUC [R, k], Spearman [C, k]).

    The AUC is the chance that an item with the property has a higher value than one without:
    0.5 is no relation, 1 and 0 are perfect detection with either sign.
    """
    rank = ranks(z, n_jobs)
    return _auc(rank, rules.matrix), _correlation(ranks(np.column_stack(list(continuous.values())), n_jobs), rank)


def verdict(auc: float) -> str:
    """Thresholds fixed in advance, on the held-out AUC of the one rule chosen on the other half."""
    strength = max(auc, 1 - auc)  # a rule that marks low values describes the column as well as one that marks high ones
    return "clear" if strength >= CLEAR else "partial" if strength >= PARTIAL else "no clear meaning"


def _half(z: np.ndarray, matrix: sparse.csr_matrix, n_jobs: int) -> dict[str, np.ndarray]:
    """What ``rule_test`` needs from one half: per rule (rows) and column of z (columns), the AUC and
    the count, sum and sum of squares of z on each side of the rule."""
    n_true = np.asarray(matrix.sum(0)).reshape(-1, 1)
    total, total_sq = matrix.T @ z, matrix.T @ (z * z)
    return {"auc": _auc(ranks(z, n_jobs), matrix), "n": len(z), "n_true": n_true, "n_false": len(z) - n_true,
            "sum_true": total, "sum_false": z.sum(0) - total, "sq_true": total_sq, "sq_false": (z * z).sum(0) - total_sq}


def rule_test(z: np.ndarray, rules: Rules, question: np.ndarray, seed: int = 0, min_share: float = MIN_SHARE,
              n_jobs: int = 8) -> list[dict]:
    """Put a description of each column of ``z`` [n, k] to the test.

    A random half of the questions chooses the rule whose AUC is furthest from 0.5. The other
    half scores that one rule: the AUC with which the value separates the tokens where the
    rule holds from the rest, and the share of the value's variance explained by replacing
    every token with the mean of its side (the two means come from the first half). The
    verdict follows from the held-out AUC alone. ``question`` [n] is each token's question.

    A rule that holds for a handful of tokens can reach any AUC while saying nothing about the
    column, so a rule must hold, and fail, for ``min_share`` of the tokens in each half. The
    rule that explains most variance in the first half is reported beside the chosen one
    (``most_variance``): the two differ when a column reacts sharply to something that is a
    small part of what moves it.
    """
    n_questions = int(question.max()) + 1
    chooses = (np.random.default_rng(seed).permutation(n_questions) < n_questions // 2)[question]
    fit, held = (_half(z[rows], rules.matrix[rows], n_jobs) for rows in (chooses, ~chooses))
    usable = np.all([np.minimum(h["n_true"], h["n_false"]) >= min_share * h["n"] for h in (fit, held)], 0).ravel()
    if not usable.any():
        raise ValueError(f"no rule holds and fails for at least {min_share:.1%} of the tokens in each half")

    with np.errstate(invalid="ignore", divide="ignore"):  # rules that are never or always true are not usable
        mean = {side: fit[f"sum_{side}"] / fit[f"n_{side}"] for side in ("true", "false")}
        residual = sum(held[f"sq_{side}"] - 2 * mean[side] * held[f"sum_{side}"] + held[f"n_{side}"] * mean[side] ** 2
                       for side in ("true", "false"))
        held_sum, held_sq = held["sum_true"] + held["sum_false"], held["sq_true"] + held["sq_false"]
        explained = 1 - residual / (held_sq - held_sum**2 / held["n"])
        centre = (fit["sum_true"] + fit["sum_false"]) / fit["n"]
        between = sum(fit[f"n_{side}"] * (mean[side] - centre) ** 2 for side in ("true", "false"))
    strength = np.where(usable[:, None], np.abs(fit["auc"] - 0.5), -1.0)
    spread = np.where(usable[:, None], between, -1.0)  # the total is the same for every rule, so this orders by share

    def scored(r: int, j: int) -> dict:
        return {"rule": rules.names[r], "share_of_tokens": float(held["n_true"][r, 0] / held["n"]),
                "choosing_auc": float(fit["auc"][r, j]), "held_out_auc": float(held["auc"][r, j]),
                "held_out_variance_explained": float(explained[r, j]),
                "mean_when_true": float(held["sum_true"][r, j] / held["n_true"][r, 0]),
                "mean_when_false": float(held["sum_false"][r, j] / held["n_false"][r, 0])}

    out = []
    for j in range(z.shape[1]):
        best = np.argsort(-strength[:, j], kind="stable")[: min(5, int(usable.sum()))]
        chosen = scored(int(best[0]), j)
        out.append({**chosen, "verdict": verdict(chosen["held_out_auc"]), "candidates": int(usable.sum()),
                    "tokens_choosing": fit["n"], "tokens_held_out": held["n"],
                    "runners_up": [scored(int(r), j) for r in best[1:]],
                    "most_variance": scored(int(spread[:, j].argmax()), j)})
    return out


# ----------------------------------------------------------------------------- evidence cards


def extreme_tokens(z: np.ndarray, tokens: Tokens, top: int = TOP) -> dict[str, list[dict]]:
    """The ``top`` tokens with the highest and the lowest value of one direction ``z`` [T], each in
    its question with the token between [[ ]]."""
    order = np.argsort(z)

    def show(rows: np.ndarray) -> list[dict]:
        out = []
        for t in rows:
            row = tokens.table.iloc[t]
            piece = tokens.vocabulary[row["piece"]]
            q = tokens.questions.iloc[row["question"]]
            text = q["text"]
            if row["special"]:  # [CLS] and [SEP] have no characters of their own
                marked = f"[[{piece}]] {text}" if row["position"] == 0 else f"{text} [[{piece}]]"
            else:
                marked = f"{text[: row['start']]}[[{text[row['start'] : row['end']]}]]{text[row['end'] :]}"
            out.append({"z": float(z[t]), "piece": piece, "set": q["set"], "question_id": q.name,
                        "position": int(row["position"]), "question": marked})
        return out

    return {"highest": show(order[-top:][::-1]), "lowest": show(order[:top])}


def piece_means(z: np.ndarray, tokens: Tokens, min_count: int = MIN_PIECE, top: int = TOP) -> dict:
    """Mean of one direction ``z`` [T] for every word piece that occurs at least ``min_count`` times:
    the ``top`` highest and lowest. Unlike single tokens, a mean says what the piece does in every context."""
    piece = tokens.table["piece"].to_numpy()
    count = np.bincount(piece)
    often = np.flatnonzero(count >= min_count)
    mean = np.bincount(piece, weights=z)[often] / count[often]
    order = np.argsort(mean)
    show = lambda rows: [{"piece": tokens.vocabulary[often[i]], "mean_z": float(mean[i]), "count": int(count[often[i]])}
                         for i in rows]
    return {"min_count": min_count, "pieces": len(often), "highest": show(order[-top:][::-1]),
            "lowest": show(order[:top])}


def _plain(values: np.ndarray) -> list[list]:
    """A table as nested lists for JSON, with None where a value is undefined."""
    return [[None if math.isnan(v) else float(v) for v in row] for row in values]


def question_probes(z: np.ndarray, tokens: Tokens, n_jobs: int = 8) -> dict[str, dict]:
    """Properties of whole questions against the five per-question summaries of each direction in ``z`` [T, k].

    Once over all questions and once within each set, because level is tied to the set. Every
    property maps to 5 * k values: entry ``s * k + j`` is summary s of direction j.
    """
    k = z.shape[1]
    lengths = torch.cat([q.lengths for q in tokens.clouds])
    # The same code that builds the selection features, applied to values that are z-scores already.
    summary = C.summaries(QueryCloud(torch.from_numpy(z), lengths), torch.zeros(k), torch.ones(k)).numpy()
    out = {}
    for group in ("all", *tokens.sets):
        rows = np.ones(len(lengths), dtype=bool) if group == "all" else (tokens.questions["set"] == group).to_numpy()
        rules, continuous = question_properties(tokens.questions[rows])
        auc, rho = probes(summary[:, rows].transpose(1, 0, 2).reshape(rows.sum(), -1), rules, continuous, n_jobs)
        out[group] = {"questions": int(rows.sum()), "share_of_questions": dict(zip(rules.names, rules.share.tolist())),
                      "auc": dict(zip(rules.names, _plain(auc))), "spearman": dict(zip(continuous, _plain(rho)))}
    return out


def cards(tokens: Tokens, basis: Tensor, names: list[str], seed: int = 0, n_jobs: int = 8,
          reference: dict | None = None) -> list[dict]:
    """One evidence card per direction in ``basis`` [768, k] (weights over the z-scored columns).

    Each direction is first scaled so that its value has standard deviation 1 over the test
    questions' tokens, like a single z-scored column, which keeps "beyond +-2" meaningful.
    ``reference`` is the result of ``probe_all`` for the same tokens. With it every AUC comes
    with the share of all 768 columns that separate the same rule at least as well, because
    most columns of a contextual encoder detect something: an AUC is only notable if few
    columns reach it.
    """
    basis = _directions(basis, len(tokens.stats[0]))
    if len(names) != basis.shape[1]:
        raise ValueError(f"{len(names)} names for {basis.shape[1]} directions")
    z = tokens.z(basis)
    scale = z[: len(tokens.clouds[0].flat)].std(0)  # the test questions come first
    if not np.all(scale > 0):  # all weights zero, or a weight on a column that never varies
        raise ValueError(f"no spread over the test questions' tokens: {[n for n, s in zip(names, scale) if not s > 0]}")
    z, basis = z / scale, basis / torch.from_numpy(scale)

    single, continuous = token_properties(tokens.table)
    auc, rho = map(_plain, probes(z, single, continuous, n_jobs))
    tested = rule_test(z, candidate_rules(tokens.table), tokens.table["question"].to_numpy(), seed, n_jobs=n_jobs)
    by_question, k = question_probes(z, tokens, n_jobs), len(names)
    if reference is not None:
        strength = dict(zip(reference["yes_no"], np.abs(np.array(reference["auc"], dtype=np.float64) - 0.5).T))
        as_strong = lambda rule, auc: float((strength[rule] >= abs(auc - 0.5)).mean()) if rule in strength else None
    shared = {"encoder": tokens.encoder, "max_seq_len": tokens.max_seq_len,
              "z_transform": "mean and standard deviation of every column over the tokens of the test questions",
              "special_tokens_included": tokens.special,
              "sets": {s: {"questions": len(q), "tokens": len(q.flat)} for s, q in zip(tokens.sets, tokens.clouds)},
              "question_mix": question_mix(tokens.questions)}
    out = []
    for j, name in enumerate(names):
        weights, x = basis[:, j], z[:, j]
        largest = torch.argsort(weights.abs(), descending=True)[:10]
        out.append({
            "name": name, **shared,
            "direction": {"column": int(largest[0]) if int((weights != 0).sum()) == 1 else None,
                          "scale": float(scale[j]),  # the weights given were divided by this
                          "largest_weights": [[int(c), float(weights[c])] for c in largest if weights[c] != 0]},
            "values": {"mean": float(x.mean()), "sd": float(x.std()), "min": float(x.min()), "max": float(x.max())},
            "tokens": extreme_tokens(x, tokens),
            "word_pieces": piece_means(x, tokens),
            "probes": {"share_of_tokens": dict(zip(single.names, single.share.tolist())),
                       "auc": {p: row[j] for p, row in zip(single.names, auc)},
                       "spearman": {p: row[j] for p, row in zip(continuous, rho)}},
            "questions": {group: {"questions": q["questions"], "summaries": list(C.SUMMARIES),
                                  "share_of_questions": q["share_of_questions"],
                                  "auc": {p: v[j::k] for p, v in q["auc"].items()},
                                  "spearman": {p: v[j::k] for p, v in q["spearman"].items()}}
                          for group, q in by_question.items()},
            "description": {**tested[j], "thresholds": {"clear": CLEAR, "partial": PARTIAL, "min_share": MIN_SHARE},
                            "seed": seed},
        })
        if reference is not None:
            card, chosen = out[-1], out[-1]["description"]
            card["probes"]["share_of_columns_as_strong"] = {p: as_strong(p, v) for p, v in card["probes"]["auc"].items()}
            chosen["share_of_columns_as_strong"] = as_strong(chosen["rule"], chosen["held_out_auc"])
            chosen["verdicts_of_all_columns"] = reference["verdicts"]
    return out


def probe_all(tokens: Tokens, basis: Tensor | None = None, seed: int = 0, block: int = 32, n_jobs: int = 8) -> dict:
    """Probes and the rule test for all 768 columns at once (or for every axis of ``basis`` [768, k]).

    The table lets a few selected columns be compared with all the others, and the verdicts
    say how often an arbitrary column gets each one. ``auc`` is [rows, yes/no rules] over all
    tokens: first the ``properties`` plain token properties, then the other candidate rules
    of ``rule_test``. ``spearman`` is [rows, continuous properties]. Unlike ``cards`` this does
    not rescale an axis to unit variance: AUCs, variance shares and verdicts do not depend on
    the scale, but the two means in ``description`` are in the units of the basis given.
    """
    d = len(tokens.stats[0])
    axes = torch.eye(d, dtype=torch.float64) if basis is None else _directions(basis, d)
    single, continuous = token_properties(tokens.table)
    candidates, question = candidate_rules(tokens.table), tokens.table["question"].to_numpy()
    continuous_rank = ranks(np.column_stack(list(continuous.values())), n_jobs)
    auc, rho, tested = [], [], []
    for start in range(0, axes.shape[1], block):  # blocks of columns keep the [T, block] float64 tables small
        z = tokens.z(axes[:, start : start + block])
        rank = ranks(z, n_jobs)
        auc.append(_auc(rank, candidates.matrix).T), rho.append(_correlation(continuous_rank, rank).T)
        tested += [{key: v for key, v in t.items() if key not in ("runners_up", "most_variance")}
                   for t in rule_test(z, candidates, question, seed, n_jobs=n_jobs)]
    verdicts = [t["verdict"] for t in tested]
    return {
        "encoder": tokens.encoder, "max_seq_len": tokens.max_seq_len, "special_tokens_included": tokens.special,
        "sets": {s: {"questions": len(q), "tokens": len(q.flat)} for s, q in zip(tokens.sets, tokens.clouds)},
        "rows": "columns" if basis is None else "axes of the basis",
        "yes_no": candidates.names, "properties": len(single.names), "share_of_tokens": candidates.share.tolist(),
        "auc": _plain(np.round(np.concatenate(auc), 4)),
        "continuous": list(continuous), "spearman": _plain(np.round(np.concatenate(rho), 4)),
        "description": tested, "verdicts": {v: verdicts.count(v) for v in ("clear", "partial", "no clear meaning")},
        "thresholds": {"clear": CLEAR, "partial": PARTIAL, "min_share": MIN_SHARE}, "seed": seed,
    }


# ----------------------------------------------------------------------------- rotated axes


def principal_axes(q: QueryCloud, stats: tuple[Tensor, Tensor], block: int = 50_000) -> tuple[Tensor, Tensor]:
    """Eigenvalues [d] (largest first) and eigenvectors [d, d] of the correlation matrix of a cloud's
    z-scored tokens. Each eigenvector is signed so that its largest weight is positive."""
    mu, sd = stats
    total = torch.zeros(len(mu), len(mu), dtype=torch.float64)
    for start in range(0, len(q.flat), block):  # blocks keep the float64 copy small
        z = (q.flat[start : start + block].double() - mu) / sd
        total += z.T @ z
    values, vectors = torch.linalg.eigh(total / len(q.flat))
    values, vectors = values.flip(0), vectors.flip(1)
    return values, vectors * torch.sign(vectors[vectors.abs().argmax(0), torch.arange(len(mu))])


def independent_axes(q: QueryCloud, stats: tuple[Tensor, Tensor], white: Tensor, seed: int = 0) -> Tensor:
    """Rotate the whitening basis ``white`` [d, r] (see ``pca_basis``) to independent axes, [d, r].

    FastICA turns the whitened components to make each output as far from a bell curve as it
    can, which tends to give axes that few tokens set off. A rotation keeps the outputs
    uncorrelated with variance 1. Axes are ordered from the heaviest tails down and signed
    so that the longer tail is the positive one.
    """
    from sklearn.decomposition import FastICA  # optional dependency (the ``analysis`` group)

    x = (((q.flat.double() - stats[0]) / stats[1]) @ white).numpy()
    rotation = FastICA(whiten=False, random_state=seed, max_iter=1000, tol=1e-5).fit(x).components_.T
    s = x @ rotation
    rotation = (rotation * np.sign((s**3).mean(0)))[:, np.argsort(-(s**4).mean(0))]
    return white @ torch.from_numpy(rotation)


def _cached(encoder: str, name: str, compute) -> dict:
    """A result that depends on an encoder's test questions only, kept under ``cache/components/``."""
    tag = C.BASE if encoder == C.BASE else _cache_tag(C.RUNS[encoder].path)  # a retrained model gets a new file
    path = CACHE / "components" / f"{name}__{tag}__L{token_limit(encoder)}.pt"
    if not path.exists():
        q = C.cloud(encoder, "test")[1]
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(compute(q, C.token_stats(q)), path.with_suffix(".tmp"))
        path.with_suffix(".tmp").rename(path)
    return torch.load(path)


def pca_basis(encoder: str, r: int) -> Tensor:
    """The first ``r`` principal axes of the z-scored token space of the test questions, [768, r] float64.

    Eigenvectors of the correlation matrix, each divided by the root of its eigenvalue, so
    ``z @ basis`` are uncorrelated and have variance 1 over the test questions' tokens. Use
    it as ``components.features(..., basis=...)`` or as the directions of ``cards``.

    Both properties belong to the default z-transform: [CLS] and [SEP] included, every token
    counted once, statistics of the test questions. Under another one the same weights still
    name the same directions, but their outputs are no longer uncorrelated or of variance 1
    (without the two special tokens: variances from 0.29 to 1.09 for the first 64 axes of
    untrained DistilBERT), so "beyond +-2" in the per-question summaries means something else.
    """
    d = _cached(encoder, "pca", lambda q, stats: dict(zip(("values", "vectors"), principal_axes(q, stats))))
    return d["vectors"][:, :r] / d["values"][:r].sqrt()


def ica_basis(encoder: str, r: int, seed: int = 0) -> Tensor:
    """``r`` independent axes of the z-scored token space of the test questions, [768, r] float64:
    ``independent_axes`` of the first ``r`` principal axes. Used like ``pca_basis``."""
    white = pca_basis(encoder, r)
    compute = lambda q, stats: {"basis": independent_axes(q, stats, white, seed)}
    return _cached(encoder, f"ica-r{r}-seed{seed}", compute)["basis"]
