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
from scipy.stats import rankdata
from torch import Tensor
from transformers import AutoTokenizer

from . import components as C
from .data import CACHE, load_queries, query_set
from .encode import QueryCloud, _cache_tag

SETS = ("test", "dev", "train")
QUESTION_WORDS = ("what", "which", "who", "whom", "whose", "when", "where", "why", "how")
QUESTION_ENTITIES = ("PERSON", "ORG", "GPE", "DATE", "NORP", "WORK_OF_ART", "ORDINAL", "CARDINAL")
ORIGINAL = "hotpotqa/hotpot_qa@1908d6afbbead072334abe2965f91bd2709910ab"

CLEAR, PARTIAL = 0.80, 0.65
MIN_SHARE = 0.01
MIN_PIECE = 20
TOP = 30


def question_types() -> pd.DataFrame:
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
    path.with_suffix(".tmp").rename(path)


@lru_cache(maxsize=None)
def _tokenizer():
    return AutoTokenizer.from_pretrained(C.BASE)


def _is_punctuation(char: str) -> bool:
    code = ord(char)
    ascii_symbol = 33 <= code <= 47 or 58 <= code <= 64 or 91 <= code <= 96 or 123 <= code <= 126
    return ascii_symbol or unicodedata.category(char).startswith("P")


def _spelling(tokenizer) -> dict[str, np.ndarray]:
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
    enc = tokenizer(texts, truncation=True, max_length=max_seq_len, return_offsets_mapping=True)
    lengths = np.array([len(ids) for ids in enc["input_ids"]])
    piece = np.concatenate(enc["input_ids"])
    start, end = np.concatenate(enc["offset_mapping"]).T
    question = np.repeat(np.arange(len(texts)), lengths)
    spelling = {name: flags[piece] for name, flags in _spelling(tokenizer).items()}
    special = spelling["special"]

    words, entities = [], []
    for i, doc in enumerate(nlp.pipe(texts, batch_size=256, n_process=n_process)):
        words += [(i, t.idx, t.idx + len(t), t.pos_, t.ent_type_, t.is_stop, t.like_num) for t in doc]
        entities.append([e.label_ for e in doc.ents])
    w = pd.DataFrame(words, columns=["question", "start", "end", "pos", "entity", "stop", "like_num"])

    stride = max(map(len, texts)) + 1
    w_question, w_start, w_end = (w[c].to_numpy() for c in ("question", "start", "end"))
    owner = np.searchsorted(w_question * stride + w_start, question * stride + start, side="right") - 1
    found = ~special & (owner >= 0) & (w_question[owner] == question) & (start < w_end[owner])
    owned = lambda column, missing: np.where(found, w[column].to_numpy()[owner], missing)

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
    paths = [CACHE / "components" / f"{kind}__{queries}__L{max_seq_len}.parquet" for kind in ("tokens", "questions")]
    if not all(p.exists() for p in paths):
        import spacy

        text, ids, tokenizer = load_queries(), query_set(queries)[0], _tokenizer()
        counts = np.bincount(np.concatenate(tokenizer(list(text.values()))["input_ids"]), minlength=len(tokenizer))
        tokens, questions = tag([text[q] for q in ids], tokenizer, spacy.load("en_core_web_sm"), counts, max_seq_len,
                                n_process)
        questions.index = pd.Index(ids, name="id")
        for table, path in zip((tokens, questions.join(question_types())), paths):
            _write(table, path)
    return pd.read_parquet(paths[0]), pd.read_parquet(paths[1])


def question_mix(questions: pd.DataFrame) -> dict[str, dict]:
    key = lambda k: " / ".join(k) if isinstance(k, tuple) else k
    count = lambda t, by: {key(k): int(n) for k, n in t.groupby(by).size().items()}
    return {name: {"questions": len(t), "type": count(t, "type"), "level": count(t, "level"),
                   "type_by_level": count(t, ["type", "level"])}
            for name, t in questions.groupby("set", sort=False)}


@dataclass
class Tokens:
    encoder: str
    max_seq_len: int
    sets: tuple[str, ...]
    special: bool
    clouds: list[QueryCloud]
    stats: tuple[Tensor, Tensor]
    table: pd.DataFrame
    questions: pd.DataFrame
    vocabulary: list[str]

    def z(self, basis: Tensor, block: int = 200_000) -> np.ndarray:
        mu, sd = self.stats
        basis = _directions(basis)
        used = (basis != 0).any(1)
        out = [((q.flat[i : i + block][:, used].double() - mu[used]) / sd[used]) @ basis[used]
               for q in self.clouds for i in range(0, len(q.flat), block)]
        return torch.cat(out).numpy()


def token_limit(encoder: str) -> int:
    return 128 if encoder == C.BASE else C.RUNS[encoder].max_seq_len


def load_tokens(encoder: str, sets: tuple[str, ...] | None = None, special: bool = True) -> Tokens:
    clouds, tables, questions, text = [], [], [], load_queries()
    for name in sets or SETS:
        try:
            ids, cloud = C.cloud(encoder, name)
        except FileNotFoundError:
            if sets is None and name != "test":
                continue
            raise
        table, q = token_table(name, token_limit(encoder))
        assert list(q.index) == ids and np.array_equal(q["n_tokens"], cloud.lengths)
        if not special:
            cloud, table = C.without_special(cloud), table[~table["special"].to_numpy()]
        table = table.assign(question=table["question"] + sum(map(len, questions)))
        clouds.append(cloud), tables.append(table)
        questions.append(q.assign(set=name, text=[text[i] for i in ids]))
    names = tuple(q["set"].iloc[0] for q in questions)
    table = pd.concat(tables, ignore_index=True)
    lengths = torch.cat([q.lengths for q in clouds]).numpy()
    rank = np.arange(len(table)) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    table["relative_position"] = rank / np.maximum(np.repeat(lengths, lengths) - 1, 1)
    vocabulary = _tokenizer().convert_ids_to_tokens(list(range(len(_tokenizer()))))
    return Tokens(encoder, token_limit(encoder), names, special, clouds, C.token_stats(clouds[0]), table,
                  pd.concat(questions), vocabulary)


def one_hot(columns: list[int], d: int = 768) -> Tensor:
    return torch.eye(d, dtype=torch.float64)[:, columns]


def _directions(basis: Tensor) -> Tensor:
    basis = basis.double()
    return basis[:, None] if basis.ndim == 1 else basis


@dataclass
class Rules:
    names: list[str]
    matrix: sparse.csr_matrix

    @classmethod
    def from_flags(cls, flags: dict[str, np.ndarray]) -> "Rules":
        return cls(list(flags), sparse.csr_matrix(np.column_stack(list(flags.values())).astype(np.float64)))

    @property
    def share(self) -> np.ndarray:
        return np.asarray(self.matrix.mean(0)).ravel()


def token_properties(table: pd.DataFrame) -> tuple[Rules, dict[str, np.ndarray]]:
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
    word, kind, level = (questions[c].to_numpy() for c in ("question_word", "type", "level"))
    flags = {f"question word: {w}": word == w for w in (*QUESTION_WORDS, "none")}
    flags["type: comparison"] = kind == "comparison"
    flags |= {f"level: {v}": level == v for v in ("easy", "medium", "hard")}
    counts = ["n_tokens", "n_words", "n_entities", *(f"n_{e}" for e in QUESTION_ENTITIES)]
    return Rules.from_flags(flags), {c: questions[c].to_numpy(dtype=np.float64) for c in counts}


def ranks(x: np.ndarray, n_jobs: int = 8) -> np.ndarray:
    with ThreadPoolExecutor(n_jobs) as pool:
        return np.stack(list(pool.map(lambda c: rankdata(c).astype(np.float64), np.ascontiguousarray(x.T))), axis=1)


def _auc(rank: np.ndarray, matrix: sparse.spmatrix) -> np.ndarray:
    n = len(rank)
    n_true = np.asarray(matrix.sum(0)).reshape(-1, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (matrix.T @ rank - n_true * (n_true + 1) / 2) / (n_true * (n - n_true))


def _correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a - a.mean(0), b - b.mean(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a.T @ b) / np.sqrt((a * a).sum(0)[:, None] * (b * b).sum(0)[None, :])


def probes(z: np.ndarray, rules: Rules, continuous: dict[str, np.ndarray],
           n_jobs: int = 8) -> tuple[np.ndarray, np.ndarray]:
    rank = ranks(z, n_jobs)
    return _auc(rank, rules.matrix), _correlation(ranks(np.column_stack(list(continuous.values())), n_jobs), rank)


def verdict(auc: float) -> str:
    strength = max(auc, 1 - auc)
    return "clear" if strength >= CLEAR else "partial" if strength >= PARTIAL else "no clear meaning"


def _half(z: np.ndarray, matrix: sparse.csr_matrix, n_jobs: int) -> dict[str, np.ndarray]:
    n_true = np.asarray(matrix.sum(0)).reshape(-1, 1)
    total, total_sq = matrix.T @ z, matrix.T @ (z * z)
    return {"auc": _auc(ranks(z, n_jobs), matrix), "n": len(z), "n_true": n_true, "n_false": len(z) - n_true,
            "sum_true": total, "sum_false": z.sum(0) - total, "sq_true": total_sq, "sq_false": (z * z).sum(0) - total_sq}


def rule_test(z: np.ndarray, rules: Rules, question: np.ndarray, seed: int = 0, min_share: float = MIN_SHARE,
              n_jobs: int = 8) -> list[dict]:
    n_questions = int(question.max()) + 1
    chooses = (np.random.default_rng(seed).permutation(n_questions) < n_questions // 2)[question]
    fit, held = (_half(z[rows], rules.matrix[rows], n_jobs) for rows in (chooses, ~chooses))
    usable = np.all([np.minimum(h["n_true"], h["n_false"]) >= min_share * h["n"] for h in (fit, held)], 0).ravel()

    with np.errstate(invalid="ignore", divide="ignore"):
        mean = {side: fit[f"sum_{side}"] / fit[f"n_{side}"] for side in ("true", "false")}
        residual = sum(held[f"sq_{side}"] - 2 * mean[side] * held[f"sum_{side}"] + held[f"n_{side}"] * mean[side] ** 2
                       for side in ("true", "false"))
        held_sum, held_sq = held["sum_true"] + held["sum_false"], held["sq_true"] + held["sq_false"]
        explained = 1 - residual / (held_sq - held_sum**2 / held["n"])
        centre = (fit["sum_true"] + fit["sum_false"]) / fit["n"]
        between = sum(fit[f"n_{side}"] * (mean[side] - centre) ** 2 for side in ("true", "false"))
    strength = np.where(usable[:, None], np.abs(fit["auc"] - 0.5), -1.0)
    spread = np.where(usable[:, None], between, -1.0)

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


def extreme_tokens(z: np.ndarray, tokens: Tokens, top: int = TOP) -> dict[str, list[dict]]:
    order = np.argsort(z)

    def show(rows: np.ndarray) -> list[dict]:
        out = []
        for t in rows:
            row = tokens.table.iloc[t]
            piece = tokens.vocabulary[row["piece"]]
            q = tokens.questions.iloc[row["question"]]
            text = q["text"]
            if row["special"]:
                marked = f"[[{piece}]] {text}" if row["position"] == 0 else f"{text} [[{piece}]]"
            else:
                marked = f"{text[: row['start']]}[[{text[row['start'] : row['end']]}]]{text[row['end'] :]}"
            out.append({"z": float(z[t]), "piece": piece, "set": q["set"], "question_id": q.name,
                        "position": int(row["position"]), "question": marked})
        return out

    return {"highest": show(order[-top:][::-1]), "lowest": show(order[:top])}


def piece_means(z: np.ndarray, tokens: Tokens, min_count: int = MIN_PIECE, top: int = TOP) -> dict:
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
    return [[None if math.isnan(v) else float(v) for v in row] for row in values]


def question_probes(z: np.ndarray, tokens: Tokens, n_jobs: int = 8) -> dict[str, dict]:
    k = z.shape[1]
    lengths = torch.cat([q.lengths for q in tokens.clouds])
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
    basis = _directions(basis)
    z = tokens.z(basis)
    scale = z[: len(tokens.clouds[0].flat)].std(0)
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
                          "scale": float(scale[j]),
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
    d = len(tokens.stats[0])
    axes = torch.eye(d, dtype=torch.float64) if basis is None else _directions(basis)
    single, continuous = token_properties(tokens.table)
    candidates, question = candidate_rules(tokens.table), tokens.table["question"].to_numpy()
    continuous_rank = ranks(np.column_stack(list(continuous.values())), n_jobs)
    auc, rho, tested = [], [], []
    for start in range(0, axes.shape[1], block):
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


def principal_axes(q: QueryCloud, stats: tuple[Tensor, Tensor], block: int = 50_000) -> tuple[Tensor, Tensor]:
    mu, sd = stats
    total = torch.zeros(len(mu), len(mu), dtype=torch.float64)
    for start in range(0, len(q.flat), block):
        z = (q.flat[start : start + block].double() - mu) / sd
        total += z.T @ z
    values, vectors = torch.linalg.eigh(total / len(q.flat))
    values, vectors = values.flip(0), vectors.flip(1)
    return values, vectors * torch.sign(vectors[vectors.abs().argmax(0), torch.arange(len(mu))])


def _cached(encoder: str, name: str, compute) -> dict:
    tag = C.BASE if encoder == C.BASE else _cache_tag(C.RUNS[encoder].path)
    path = CACHE / "components" / f"{name}__{tag}__L{token_limit(encoder)}.pt"
    if not path.exists():
        q = C.cloud(encoder, "test")[1]
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(compute(q, C.token_stats(q)), path.with_suffix(".tmp"))
        path.with_suffix(".tmp").rename(path)
    return torch.load(path)


def pca_basis(encoder: str, r: int) -> Tensor:
    d = _cached(encoder, "pca", lambda q, stats: dict(zip(("values", "vectors"), principal_axes(q, stats))))
    return d["vectors"][:, :r] / d["values"][:r].sqrt()
