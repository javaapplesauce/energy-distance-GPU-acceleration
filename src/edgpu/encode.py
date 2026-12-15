from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from transformers import AutoModel, AutoTokenizer

from .data import CACHE, Subset, load_corpus, load_qrels, load_queries, query_set
from .energy import pooled
from .timing import timed


@dataclass
class QueryCloud:
    flat: Tensor
    lengths: Tensor

    def __len__(self) -> int:
        return len(self.lengths)

    def offsets(self) -> Tensor:
        return torch.cumsum(self.lengths, 0) - self.lengths

    def clouds(self) -> list[Tensor]:
        return list(torch.split(self.flat, self.lengths.tolist()))

    def select(self, idx: Tensor) -> QueryCloud:
        clouds = self.clouds()
        return QueryCloud(torch.cat([clouds[i] for i in idx.tolist()]), self.lengths[idx])

    def padded(self, idx: Tensor) -> tuple[Tensor, Tensor]:
        lengths = self.lengths[idx]
        longest = int(lengths.max())
        pos = torch.arange(longest)
        mask = pos[None, :] < lengths[:, None]
        rows = (self.offsets()[idx][:, None] + pos[None, :])[mask]
        x = self.flat.new_zeros(len(idx), longest, self.flat.shape[1])
        x[mask] = self.flat[rows]
        return x, mask


class Encoder:
    def __init__(self, model, device: str | torch.device = "cpu", max_seq_len: int = 128, tokenizer=None):
        self.device = torch.device(device)
        self.max_seq_len = max_seq_len
        if isinstance(model, str):
            self.tokenizer = AutoTokenizer.from_pretrained(model)
            self.model = AutoModel.from_pretrained(model).to(self.device).eval()
        else:
            self.tokenizer, self.model = tokenizer, model

    def _forward(self, texts: list[str]) -> tuple[Tensor, Tensor]:
        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_seq_len,
                               return_tensors="pt").to(self.device)
        return self.model(**batch).last_hidden_state, batch["attention_mask"].bool()

    @torch.inference_mode()
    def encode_queries(self, texts: list[str], batch_size: int = 128) -> QueryCloud:
        flat, lengths = [], []
        for i in range(0, len(texts), batch_size):
            hidden, mask = self._forward(texts[i : i + batch_size])
            flat.append(hidden[mask].float().cpu())
            lengths.append(mask.sum(1).cpu())
        return QueryCloud(torch.cat(flat), torch.cat(lengths))

    @torch.inference_mode()
    def encode_docs(self, texts: list[str], batch_size: int = 128) -> Tensor:
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]), reverse=True)
        out = None
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            vecs = pooled(*self._forward([texts[j] for j in idx])).float().cpu()
            if out is None:
                out = torch.empty(len(texts), vecs.shape[1])
            out[idx] = vecs
        return out

    @torch.inference_mode()
    def encode_doc_clouds(self, texts: list[str], batch_size: int = 128, storage_path: Path | None = None) -> QueryCloud:
        ids = self.tokenizer(texts, truncation=True, max_length=self.max_seq_len)["input_ids"]
        lengths = torch.tensor([len(i) for i in ids])
        offsets = torch.cumsum(lengths, 0) - lengths
        shape = (int(lengths.sum()), self.model.config.hidden_size)
        if storage_path is None:
            flat = torch.empty(shape)
        else:
            flat = torch.from_file(str(storage_path), True, shape[0] * shape[1], dtype=torch.float32).view(shape)
        order = torch.argsort(lengths, descending=True, stable=True)
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            pos = torch.arange(int(lengths[idx[0]]))
            mask = pos[None, :] < lengths[idx][:, None]
            input_ids = torch.full(mask.shape, self.tokenizer.pad_token_id)
            input_ids[mask] = torch.tensor([t for j in idx.tolist() for t in ids[j]])
            hidden = self.model(input_ids=input_ids.to(self.device),
                                attention_mask=mask.long().to(self.device)).last_hidden_state
            flat[(offsets[idx][:, None] + pos[None, :])[mask]] = hidden[mask.to(self.device)].float().cpu()
        return QueryCloud(flat, lengths)


@dataclass
class Embedded:
    query_ids: list[str]
    doc_ids: list[str]
    queries: QueryCloud
    docs: Tensor
    encode_queries_s: float
    encode_docs_s: float | None
    doc_clouds: QueryCloud | None = None
    encode_doc_clouds_s: float | None = None


def model_name(model: str) -> str:
    return Path(model).name if Path(model).is_dir() else model.replace("/", "_")


def _cache_tag(model: str) -> str:
    weights = Path(model) / "model.safetensors"
    return f"{model_name(model)}-{int(weights.stat().st_mtime)}" if weights.exists() else model_name(model)


def embed_subset(subset: Subset, model: str, device: str | torch.device, max_seq_len: int = 128,
                 use_cache: bool = True, doc_clouds: bool = False, mmap_doc_clouds: bool = False) -> Embedded:
    device = torch.device(device)
    path = CACHE / "emb" / f"{_cache_tag(model)}__{subset.name}__{str(device).replace(':', '')}__L{max_seq_len}.pt"
    cloud_path = path.with_name(f"{path.stem}__docclouds.pt")
    mapped_path = cloud_path.with_suffix(".mmap.pt")
    have = use_cache and path.exists()
    have_clouds = use_cache and (cloud_path.exists() or mmap_doc_clouds and mapped_path.exists())

    if not have or doc_clouds and not have_clouds:
        encoder = Encoder(model, device, max_seq_len)
        encoder.encode_queries(["warm up"])  # keeps CUDA start-up out of the timings
    if have:
        d = torch.load(path)
        emb = Embedded(d["query_ids"], d["doc_ids"], QueryCloud(d["flat"], d["lengths"]), d["docs"],
                       d["encode_queries_s"], d["encode_docs_s"])
    else:
        query_ids, doc_ids = list(subset.queries), list(subset.corpus)
        queries, t_q = timed(lambda: encoder.encode_queries([subset.queries[q] for q in query_ids]), device)
        docs, t_d = timed(lambda: encoder.encode_docs([subset.corpus[d] for d in doc_ids]), device)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"query_ids": query_ids, "doc_ids": doc_ids, "flat": queries.flat, "lengths": queries.lengths,
                    "docs": docs, "encode_queries_s": t_q, "encode_docs_s": t_d}, path)
        emb = Embedded(query_ids, doc_ids, queries, docs, t_q, t_d)

    if not doc_clouds:
        return emb
    if use_cache and mmap_doc_clouds and mapped_path.exists():
        d = torch.load(mapped_path)
        shape = d["flat_shape"]
        flat = torch.from_file(str(mapped_path.with_name(d["flat_file"])), False, shape[0] * shape[1],
                               dtype=torch.float32).view(shape)
        emb.doc_clouds, emb.encode_doc_clouds_s = QueryCloud(flat, d["lengths"]), d["encode_doc_clouds_s"]
    elif have_clouds:
        d = torch.load(cloud_path, mmap=mmap_doc_clouds)
        emb.doc_clouds, emb.encode_doc_clouds_s = QueryCloud(d["flat"], d["lengths"]), d["encode_doc_clouds_s"]
    else:
        backing = cloud_path.with_suffix(".mmap.bin") if mmap_doc_clouds else None
        clouds, t = timed(lambda: encoder.encode_doc_clouds([subset.corpus[d] for d in emb.doc_ids], storage_path=backing),
                          device)
        if mmap_doc_clouds:
            torch.save({"flat_file": backing.name, "flat_shape": list(clouds.flat.shape), "lengths": clouds.lengths,
                        "encode_doc_clouds_s": t}, mapped_path)
        else:
            torch.save({"flat": clouds.flat, "lengths": clouds.lengths, "encode_doc_clouds_s": t}, cloud_path)
        emb.doc_clouds, emb.encode_doc_clouds_s = clouds, t
    return emb


def embed_queries(model: str, queries: str, device: str | torch.device | None = None,
                  max_seq_len: int = 128) -> tuple[list[str], QueryCloud]:
    path = CACHE / "emb" / f"{_cache_tag(model)}__queries-{queries}__L{max_seq_len}.pt"
    if path.exists():
        d = torch.load(path)
        return d["query_ids"], QueryCloud(d["flat"], d["lengths"])
    if queries.endswith("-test"):
        dataset = queries.removesuffix("-test")
        query_ids, text = sorted(load_qrels("test", dataset)), load_queries(dataset)
    else:
        query_ids, text = query_set(queries)[0], load_queries()
    cloud = Encoder(model, device, max_seq_len).encode_queries([text[q] for q in query_ids])
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"query_ids": query_ids, "flat": cloud.flat, "lengths": cloud.lengths}, path)
    return query_ids, cloud


def embed_full_corpus(model: str, device: str | torch.device, max_seq_len: int = 128, dataset: str = "hotpotqa",
                      queries: str = "test", part_size: int = 250_000) -> Embedded:
    corpus, queries_text = load_corpus(dataset), load_queries(dataset)
    query_ids = sorted(load_qrels("test", dataset)) if queries == "test" else query_set(queries)[0]
    part_dir = CACHE / "emb" / f"{_cache_tag(model)}__{'full' if dataset == 'hotpotqa' else dataset}__L{max_seq_len}"
    part_dir.mkdir(parents=True, exist_ok=True)

    encoder = Encoder(model, device, max_seq_len)
    encoder.encode_queries(["warm up"])
    queries, t_q = timed(lambda: encoder.encode_queries([queries_text[q] for q in query_ids]), device)

    n = len(corpus)
    docs = torch.empty(n, encoder.model.config.hidden_size)
    seconds, encoded = 0.0, 0
    for start in range(0, n, part_size):
        stop = min(start + part_size, n)
        path = part_dir / f"docs-{start:08d}.pt"
        if path.exists():
            docs[start:stop] = torch.load(path)
            continue
        vecs, t = timed(lambda: encoder.encode_docs(corpus["doc"].iloc[start:stop].tolist()), device)
        torch.save(vecs, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").rename(path)
        docs[start:stop] = vecs
        seconds, encoded = seconds + t, encoded + stop - start
        rate = encoded / seconds
        print(f"encoded {stop:,}/{n:,} passages | {rate:,.0f} per second | about {(n - stop) / rate / 60:.0f} min left",
              flush=True)
    return Embedded(query_ids, corpus.index.tolist(), queries, docs, t_q, seconds if encoded == n else None)
