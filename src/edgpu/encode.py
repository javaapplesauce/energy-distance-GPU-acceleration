"""Turn text into vectors with a DistilBERT-style encoder.

Queries keep one vector per token (the "cloud"); documents are mean-pooled to one vector.
``[CLS]`` and ``[SEP]`` count as tokens and nothing is L2-normalised, as in the prior work.
For the "ed-cloud" similarity documents are kept as clouds too (``encode_doc_clouds``).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import torch
from torch import Tensor
from transformers import AutoModel, AutoTokenizer

from .data import CACHE, Subset, load_corpus, load_qrels, load_queries, query_set
from .timing import timed


@dataclass
class QueryCloud:
    """Token vectors of all queries, stored without padding.

    ``flat`` is [T, d] with the queries' tokens back to back; ``lengths`` is [Q].
    Documents kept as clouds use the same layout (``DocCloud``).
    """

    flat: Tensor
    lengths: Tensor

    def __len__(self) -> int:
        return len(self.lengths)

    def offsets(self) -> Tensor:
        return torch.cumsum(self.lengths, 0) - self.lengths

    def clouds(self) -> list[Tensor]:
        return list(torch.split(self.flat, self.lengths.tolist()))

    def select(self, idx: Tensor) -> "QueryCloud":
        clouds = self.clouds()
        return QueryCloud(torch.cat([clouds[i] for i in idx.tolist()]), self.lengths[idx])

    def padded(self, idx: Tensor) -> tuple[Tensor, Tensor]:
        """Padded batch for the queries in ``idx``: ([b, L, d], [b, L] bool), L = longest in batch."""
        lengths = self.lengths[idx]
        longest = int(lengths.max())
        pos = torch.arange(longest)
        mask = pos[None, :] < lengths[:, None]
        rows = (self.offsets()[idx][:, None] + pos[None, :])[mask]
        x = self.flat.new_zeros(len(idx), longest, self.flat.shape[1])
        x[mask] = self.flat[rows]
        return x, mask


DocCloud = QueryCloud


class Encoder:
    def __init__(self, model, device: str | torch.device = "cpu", max_seq_len: int = 128, tokenizer=None):
        """``model`` is a name or path, or an already loaded module together with its ``tokenizer``."""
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
        hidden = self.model(**batch).last_hidden_state
        return hidden, batch["attention_mask"].bool()

    @torch.inference_mode()
    def encode_queries(self, texts: list[str], batch_size: int = 128) -> QueryCloud:
        flat, lengths = [], []
        for i in range(0, len(texts), batch_size):
            hidden, mask = self._forward(texts[i : i + batch_size])
            flat.append(hidden[mask].float().cpu())  # row-major: tokens stay grouped by query
            lengths.append(mask.sum(1).cpu())
        return QueryCloud(torch.cat(flat), torch.cat(lengths))

    @torch.inference_mode()
    def encode_docs(self, texts: list[str], batch_size: int = 128) -> Tensor:
        """Mean-pooled document vectors, [N, d] float32 on the CPU, in input order."""
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]), reverse=True)  # similar lengths together
        out = None
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            hidden, mask = self._forward([texts[j] for j in idx])
            w = mask.to(hidden.dtype)
            vecs = ((hidden * w[:, :, None]).sum(1) / w.sum(1, keepdim=True).clamp_min(1)).float().cpu()
            if out is None:
                out = torch.empty(len(texts), vecs.shape[1])
            out[idx] = vecs
        return out


    @torch.inference_mode()
    def encode_doc_clouds(self, texts: list[str], batch_size: int = 128,
                          storage_path: Path | None = None) -> DocCloud:
        """Every token vector of every document, in input order: about 2.4 GB per million tokens.

        Documents are tokenised first, so the result is allocated once and batches group
        documents with the same number of tokens. The mean of a document's cloud is its
        ``encode_docs`` vector.
        """
        ids = self.tokenizer(texts, truncation=True, max_length=self.max_seq_len)["input_ids"]
        lengths = torch.tensor([len(i) for i in ids])
        offsets = torch.cumsum(lengths, 0) - lengths
        shape = (int(lengths.sum()), self.model.config.hidden_size)
        if storage_path is None:
            flat = torch.empty(shape)
        else:
            # File-backed FP32 storage preserves the same batches and token values
            # while allowing the OS to evict pages on memory-limited machines.
            flat = torch.from_file(str(storage_path), shared=True, size=shape[0] * shape[1],
                                   dtype=torch.float32).view(shape)
        order = torch.argsort(lengths, descending=True, stable=True)
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            pos = torch.arange(int(lengths[idx[0]]))  # the first document of a batch is its longest
            mask = pos[None, :] < lengths[idx][:, None]
            input_ids = torch.full(mask.shape, self.tokenizer.pad_token_id)
            input_ids[mask] = torch.tensor([t for j in idx.tolist() for t in ids[j]])
            hidden = self.model(input_ids=input_ids.to(self.device),
                                attention_mask=mask.long().to(self.device)).last_hidden_state
            flat[(offsets[idx][:, None] + pos[None, :])[mask]] = hidden[mask.to(self.device)].float().cpu()
        return DocCloud(flat, lengths)


@dataclass
class Embedded:
    """Queries and documents turned into vectors, with the IDs that label their rows."""

    query_ids: list[str]
    doc_ids: list[str]
    queries: QueryCloud
    docs: Tensor
    encode_queries_s: float
    encode_docs_s: float | None  # None when the vectors came from the cache
    doc_clouds: DocCloud | None = None  # only when asked for: the documents' token vectors
    encode_doc_clouds_s: float | None = None


def model_name(model: str) -> str:
    """Name used in result paths: a local model's folder name, or the hub id."""
    return Path(model).name if Path(model).is_dir() else model.replace("/", "_")


def _cache_tag(model: str) -> str:
    """Cache key. A retrained local model gets a new one, so stale vectors are never reused."""
    weights = Path(model) / "model.safetensors"
    return f"{model_name(model)}-{int(weights.stat().st_mtime)}" if weights.exists() else model_name(model)


def _load_mapped_cloud(path: Path) -> tuple[DocCloud, float]:
    """Load small metadata and map raw FP32 storage without deserialising the corpus."""
    data = torch.load(path)
    if Path(data['flat_file']).name != data['flat_file']:
        raise ValueError('mapped cloud backing file must be in the cache directory')
    shape = tuple(data['flat_shape'])
    backing = path.with_name(data['flat_file'])
    count = shape[0] * shape[1]
    if backing.stat().st_size != count * 4:
        raise ValueError('mapped cloud backing file has an unexpected size')
    flat = torch.from_file(str(backing), shared=False, size=count, dtype=torch.float32).view(shape)
    return DocCloud(flat, data['lengths']), data['encode_doc_clouds_s']


def embed_subset(subset: Subset, model: str, device: str | torch.device, max_seq_len: int = 128,
                 use_cache: bool = True, doc_clouds: bool = False,
                 mmap_doc_clouds: bool = False) -> Embedded:
    """Encode a subset's queries and documents on ``device``, caching the result on disk.

    ``doc_clouds`` also returns every document's token vectors, cached in a file of their own.
    ``mmap_doc_clouds`` keeps that FP32 cache file-backed, including during encoding;
    it changes storage only. Raw token storage is retained with small metadata,
    avoiding a second full-corpus serialisation and allocation.
    """
    device = torch.device(device)
    path = CACHE / "emb" / f"{_cache_tag(model)}__{subset.name}__{str(device).replace(':', '')}__L{max_seq_len}.pt"
    cloud_path = path.with_name(f"{path.stem}__docclouds.pt")
    mapped_path = cloud_path.with_suffix('.mmap.pt')
    query_ids, doc_ids = list(subset.queries), list(subset.corpus)
    encoders = []

    def encoder() -> Encoder:
        if not encoders:
            encoders.append(Encoder(model, device, max_seq_len))
            encoders[0].encode_queries(["warm up"])  # one-off CUDA start-up cost stays out of the timings
        return encoders[0]

    if use_cache and path.exists():
        d = torch.load(path)
        emb = Embedded(d["query_ids"], d["doc_ids"], QueryCloud(d["flat"], d["lengths"]), d["docs"],
                       d["encode_queries_s"], d["encode_docs_s"])
    else:
        encoder()
        queries, t_q = timed(lambda: encoder().encode_queries([subset.queries[q] for q in query_ids]), device)
        docs, t_d = timed(lambda: encoder().encode_docs([subset.corpus[d] for d in doc_ids]), device)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"query_ids": query_ids, "doc_ids": doc_ids, "flat": queries.flat, "lengths": queries.lengths,
                    "docs": docs, "encode_queries_s": t_q, "encode_docs_s": t_d}, path)
        emb = Embedded(query_ids, doc_ids, queries, docs, t_q, t_d)

    if doc_clouds and mmap_doc_clouds and use_cache and mapped_path.exists():
        emb.doc_clouds, emb.encode_doc_clouds_s = _load_mapped_cloud(mapped_path)
    elif doc_clouds and use_cache and cloud_path.exists():
        d = torch.load(cloud_path, mmap=mmap_doc_clouds)
        emb.doc_clouds, emb.encode_doc_clouds_s = DocCloud(d["flat"], d["lengths"]), d["encode_doc_clouds_s"]
    elif doc_clouds:
        encoder()
        storage_path = cloud_path.with_suffix('.mmap.bin.tmp') if mmap_doc_clouds else None
        clouds, t = timed(lambda: encoder().encode_doc_clouds(
            [subset.corpus[d] for d in emb.doc_ids], storage_path=storage_path), device)
        if mmap_doc_clouds:
            backing = cloud_path.with_suffix('.mmap.bin')
            with storage_path.open('rb') as handle:
                os.fsync(handle.fileno())
            storage_path.replace(backing)
            pending = mapped_path.with_suffix('.pt.tmp')
            torch.save({'flat_file': backing.name, 'flat_shape': list(clouds.flat.shape),
                        'lengths': clouds.lengths, 'encode_doc_clouds_s': t}, pending)
            pending.replace(mapped_path)
        else:
            torch.save({"flat": clouds.flat, "lengths": clouds.lengths, "encode_doc_clouds_s": t}, cloud_path)
        emb.doc_clouds, emb.encode_doc_clouds_s = clouds, t
    return emb


def embed_queries(model: str, queries: str, device: str | torch.device | None = None,
                  max_seq_len: int = 128) -> tuple[list[str], QueryCloud]:
    """Token vectors of a whole query set, cached on disk. Returns (query ids, cloud).

    ``queries`` is a HotpotQA set known to ``data.query_set`` (``test``, ``dev``, ``train``)
    or ``<dataset>-test`` for another BEIR dataset. With ``device=None`` the cache must exist.
    """
    path = CACHE / "emb" / f"{_cache_tag(model)}__queries-{queries}__L{max_seq_len}.pt"
    if path.exists():
        d = torch.load(path)
        return d["query_ids"], QueryCloud(d["flat"], d["lengths"])
    if device is None:
        raise FileNotFoundError(f"{path.name} is not cached; pass a device to encode it")
    if queries.endswith("-test"):
        dataset = queries.removesuffix("-test")
        query_ids, text = sorted(load_qrels("test", dataset)), load_queries(dataset)
    else:
        query_ids, text = query_set(queries)[0], load_queries()
    cloud = Encoder(model, device, max_seq_len).encode_queries([text[q] for q in query_ids])
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"query_ids": query_ids, "flat": cloud.flat, "lengths": cloud.lengths}, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").rename(path)
    return query_ids, cloud


def embed_full_corpus(model: str, device: str | torch.device, max_seq_len: int = 128,
                      part_size: int = 250_000, dataset: str = "hotpotqa", queries: str = "test") -> Embedded:
    """Encode a dataset's test queries and its whole corpus on ``device``.

    For HotpotQA that is 7,405 queries and 5.23M passages. Passages are encoded in parts
    that are saved as they finish, so an interrupted run resumes where it stopped.
    ``queries="dev"`` encodes HotpotQA's 4,358 held-out dev queries instead of the test queries.
    """
    corpus, queries_text = load_corpus(dataset), load_queries(dataset)
    query_ids = sorted(load_qrels("test", dataset)) if queries == "test" else query_set(queries)[0]
    name = "full" if dataset == "hotpotqa" else dataset
    part_dir = CACHE / "emb" / f"{_cache_tag(model)}__{name}__L{max_seq_len}"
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
        path.with_suffix(".tmp").rename(path)  # a part only counts once it is completely written
        docs[start:stop] = vecs
        seconds, encoded = seconds + t, encoded + stop - start
        rate = encoded / seconds
        print(f"encoded {stop:,}/{n:,} passages | {rate:,.0f} per second | about {(n - stop) / rate / 60:.0f} min left",
              flush=True)
    return Embedded(query_ids, corpus.index.tolist(), queries, docs, t_q, seconds if encoded == n else None)
