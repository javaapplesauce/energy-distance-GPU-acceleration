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

SPECS: dict[str, dict] = {
    "tiny": dict(split="test", n_queries=50, n_docs=None, seed=0),
    "small": dict(split="test", n_queries=50, n_docs=1000, seed=0),
    "report50k": dict(split="test", n_queries=None, n_docs=50_000, seed=0),
    "dev20": dict(split="dev", query_fraction=0.2, n_docs=None, seed=42),
}


@dataclass
class Subset:
    name: str
    queries: dict[str, str]
    corpus: dict[str, str]
    qrels: dict[str, dict[str, int]]


def _hf(repo: str, filename: str) -> str:
    return hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset")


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
    df = pd.read_parquet(_hf(f"BeIR/{dataset}", "corpus/corpus-00000-of-00001.parquet"))
    df["_id"] = df["_id"].astype(str)
    df = df.set_index("_id")
    df["doc"] = (df["title"].fillna("") + " " + df["text"].fillna("")).str.strip()
    return df[["doc"]]


def query_set(name: str) -> tuple[list[str], dict[str, dict[str, int]]]:
    # "dev" is the held-out part: the dev queries outside dev20
    qrels = load_qrels(name)
    if name != "dev":
        return sorted(qrels), qrels
    dev20 = set(json.loads((SUBSET_IDS / "dev20.ids.json").read_text())["query_ids"])
    return sorted(q for q in qrels if q not in dev20), qrels


def draw_ids(split: str, n_queries: int | None = None, n_docs: int | None = None,
             query_fraction: float | None = None, seed: int = 0) -> tuple[list[str], list[str]]:
    qrels = load_qrels(split)
    query_ids = sorted(qrels)
    if query_fraction is not None:
        n_queries = int(len(query_ids) * query_fraction)
    if n_queries is not None and n_queries < len(query_ids):
        query_ids = sorted(random.Random(seed).sample(query_ids, n_queries))
    gold = {d for q in query_ids for d, s in qrels[q].items() if s >= 1}
    doc_ids = sorted(gold)
    if n_docs is not None and n_docs > len(doc_ids):
        doc_ids += sorted(set(load_corpus().index) - gold)[: n_docs - len(doc_ids)]
    return query_ids, doc_ids


def build_subset(name: str) -> Subset:
    ids_path = SUBSET_IDS / f"{name}.ids.json"
    spec = SPECS[name]
    if ids_path.exists():
        ids = json.loads(ids_path.read_text())
        query_ids, doc_ids = ids["query_ids"], ids["doc_ids"]
    else:
        query_ids, doc_ids = draw_ids(**spec)
        ids_path.write_text(json.dumps({"spec": spec, "query_ids": query_ids, "doc_ids": doc_ids}))

    queries, qrels, corpus = load_queries(), load_qrels(spec["split"]), load_corpus()
    subset = Subset(name, {q: queries[q] for q in query_ids}, dict(zip(doc_ids, corpus.loc[doc_ids, "doc"])),
                    {q: qrels[q] for q in query_ids})
    out = CACHE / "subsets" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"queries": subset.queries, "corpus": subset.corpus, "qrels": subset.qrels}))
    return subset


def load_subset(name: str) -> Subset:
    path = CACHE / "subsets" / f"{name}.json"
    if not path.exists():
        return build_subset(name)
    d = json.loads(path.read_text())
    return Subset(name, d["queries"], d["corpus"], d["qrels"])


def load_train_pairs() -> pd.DataFrame:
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
