"""HotpotQA (BEIR) loading and deterministic sub-sampling.

A subset is a fixed list of query IDs and document IDs. The ID lists are written to
``data/subsets/<name>.ids.json`` (committed, so every run and every teammate uses the
same sample); the matching text is materialised under ``cache/subsets/``.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache"
SUBSET_IDS = ROOT / "data" / "subsets"

# name -> how the subset is drawn. ``n_docs=None`` keeps only the gold documents.
SPECS: dict[str, dict] = {
    # 50 test queries + their gold docs. Every HotpotQA query has exactly 2, so 100 docs.
    "tiny": dict(split="test", n_queries=50, n_docs=None, seed=0),
    # Same 50 queries, corpus filled with distractors to 1,000 docs.
    "small": dict(split="test", n_queries=50, n_docs=1000, seed=0),
    # The report's test subset: all 7,405 queries, gold docs + distractors to 50,000.
    "report50k": dict(split="test", n_queries=None, n_docs=50_000, seed=0),
    # Model selection during training: 20% of dev queries, relevant docs only.
    "dev20": dict(split="dev", query_fraction=0.2, n_docs=None, seed=42),
}


@dataclass
class Subset:
    name: str
    queries: dict[str, str]  # query id -> text
    corpus: dict[str, str]  # doc id -> "title text"
    qrels: dict[str, dict[str, int]]  # query id -> {doc id: relevance}


def _hf(repo: str, filename: str) -> str:
    return hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset")


# The loaders take any BEIR dataset name (the Hub repos BeIR/<name> and BeIR/<name>-qrels
# share one layout). Everything else in this module is about HotpotQA, the default.


@lru_cache(maxsize=None)
def load_queries(dataset: str = "hotpotqa") -> dict[str, str]:
    df = pd.read_parquet(_hf(f"BeIR/{dataset}", "queries/queries-00000-of-00001.parquet"))
    return dict(zip(df["_id"].astype(str), df["text"]))


@lru_cache(maxsize=None)
def load_qrels(split: str, dataset: str = "hotpotqa") -> dict[str, dict[str, int]]:
    df = pd.read_csv(_hf(f"BeIR/{dataset}-qrels", f"{split}.tsv"), sep="\t", dtype=str)
    df.columns = [c.strip() for c in df.columns]
    qrels: dict[str, dict[str, int]] = {}
    for qid, did, score in zip(df["query-id"], df["corpus-id"], df["score"].astype(int)):
        qrels.setdefault(qid, {})[did] = score
    return qrels


@lru_cache(maxsize=None)
def load_corpus(dataset: str = "hotpotqa") -> pd.DataFrame:
    """A dataset's whole corpus, indexed by doc id, with a ready-to-encode ``doc`` column."""
    df = pd.read_parquet(_hf(f"BeIR/{dataset}", "corpus/corpus-00000-of-00001.parquet"))
    df["_id"] = df["_id"].astype(str)
    df = df.set_index("_id")
    # Same document text the prior evaluator encodes: title + " " + text.
    df["doc"] = (df["title"].fillna("") + " " + df["text"].fillna("")).str.strip()
    return df[["doc"]]


def heldout_dev_ids() -> list[str]:
    """The 4,358 dev queries outside ``dev20``: used neither for training nor to pick an epoch."""
    dev20 = set(json.loads((SUBSET_IDS / "dev20.ids.json").read_text())["query_ids"])
    return sorted(q for q in load_qrels("dev") if q not in dev20)


def query_set(name: str) -> tuple[list[str], dict[str, dict[str, int]]]:
    """Query IDs and qrels of a HotpotQA query set: ``test``, ``train``, or ``dev`` (held-out part only)."""
    qrels = load_qrels(name)
    return (heldout_dev_ids() if name == "dev" else sorted(qrels)), qrels


def _gold(qrels: dict[str, dict[str, int]], query_ids: list[str]) -> set[str]:
    return {d for q in query_ids for d, s in qrels[q].items() if s >= 1}


def draw_ids(split: str, n_queries: int | None = None, n_docs: int | None = None,
             query_fraction: float | None = None, seed: int = 0) -> tuple[list[str], list[str]]:
    """Pick query and document IDs for a subset.

    Distractors follow the report's rule: non-gold doc IDs sorted as strings, lowest first,
    until the corpus has ``n_docs`` documents.
    """
    qrels = load_qrels(split)
    query_ids = sorted(qrels)
    if query_fraction is not None:
        n_queries = int(len(query_ids) * query_fraction)
    if n_queries is not None and n_queries < len(query_ids):
        query_ids = sorted(random.Random(seed).sample(query_ids, n_queries))
    gold = _gold(qrels, query_ids)
    doc_ids = sorted(gold)
    if n_docs is not None and n_docs > len(doc_ids):
        distractors = sorted(set(load_corpus().index) - gold)
        doc_ids += distractors[: n_docs - len(doc_ids)]
    return query_ids, doc_ids


def build_subset(name: str) -> Subset:
    """Draw (or re-read) the ID lists for ``name`` and materialise their text."""
    ids_path = SUBSET_IDS / f"{name}.ids.json"
    spec = SPECS[name]
    if ids_path.exists():
        ids = json.loads(ids_path.read_text())
        query_ids, doc_ids = ids["query_ids"], ids["doc_ids"]
    else:
        query_ids, doc_ids = draw_ids(**spec)
        ids_path.parent.mkdir(parents=True, exist_ok=True)
        ids_path.write_text(json.dumps({"spec": spec, "query_ids": query_ids, "doc_ids": doc_ids}))

    queries, qrels, corpus = load_queries(), load_qrels(spec["split"]), load_corpus()
    subset = Subset(
        name=name,
        queries={q: queries[q] for q in query_ids},
        corpus=dict(zip(doc_ids, corpus.loc[doc_ids, "doc"])),
        qrels={q: qrels[q] for q in query_ids},
    )
    out = CACHE / "subsets" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"queries": subset.queries, "corpus": subset.corpus, "qrels": subset.qrels}))
    return subset


def load_subset(name: str) -> Subset:
    path = CACHE / "subsets" / f"{name}.json"
    if not path.exists():
        return build_subset(name)
    d = json.loads(path.read_text())
    return Subset(name=name, queries=d["queries"], corpus=d["corpus"], qrels=d["qrels"])


def load_train_pairs() -> pd.DataFrame:
    """One (query, gold document) row per HotpotQA train qrel: 170,000 pairs."""
    path = CACHE / "train_pairs.parquet"
    if path.exists():
        return pd.read_parquet(path)
    queries, qrels, corpus = load_queries(), load_qrels("train"), load_corpus()
    rows = [(q, d) for q, docs in qrels.items() for d, s in docs.items() if s >= 1]
    df = pd.DataFrame(rows, columns=["query_id", "doc_id"])
    df["query"] = df["query_id"].map(queries)
    df["doc"] = corpus.loc[df["doc_id"], "doc"].to_numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df
