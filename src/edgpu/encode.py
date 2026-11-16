"""Turn text into vectors with a DistilBERT-style encoder.

Queries keep one vector per token (the "cloud"); documents are mean-pooled to one vector.
``[CLS]`` and ``[SEP]`` count as tokens and nothing is L2-normalised, as in the prior work.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from transformers import AutoModel, AutoTokenizer

from .data import CACHE, Subset
from .timing import timed


@dataclass
class QueryCloud:
    """Token vectors of all queries, stored without padding.

    ``flat`` is [T, d] with the queries' tokens back to back; ``lengths`` is [Q].
    """

    flat: Tensor
    lengths: Tensor

    def __len__(self) -> int:
        return len(self.lengths)

    def offsets(self) -> Tensor:
        return torch.cumsum(self.lengths, 0) - self.lengths

    def cloud(self, q: int) -> Tensor:
        start = int(self.offsets()[q])
        return self.flat[start : start + int(self.lengths[q])]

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


@dataclass
class Embedded:
    """A subset turned into vectors, with the IDs that label its rows."""

    query_ids: list[str]
    doc_ids: list[str]
    queries: QueryCloud
    docs: Tensor
    encode_queries_s: float
    encode_docs_s: float


def model_tag(model: str) -> str:
    """Short name for result and cache paths; a retrained local model gets a new tag."""
    path = Path(model)
    weights = path / "model.safetensors"
    if weights.exists():
        return f"{path.name}-{int(weights.stat().st_mtime)}"
    return model.replace("/", "_")


def embed_subset(subset: Subset, model: str, device: str | torch.device, max_seq_len: int = 128,
                 use_cache: bool = True) -> Embedded:
    """Encode a subset's queries and documents on ``device``, caching the result on disk."""
    device = torch.device(device)
    name = f"{model_tag(model)}__{subset.name}__{str(device).replace(':', '')}__L{max_seq_len}.pt"
    path = CACHE / "emb" / name
    if use_cache and path.exists():
        d = torch.load(path)
        return Embedded(d["query_ids"], d["doc_ids"], QueryCloud(d["flat"], d["lengths"]), d["docs"],
                        d["encode_queries_s"], d["encode_docs_s"])
    encoder = Encoder(model, device, max_seq_len)
    encoder.encode_queries(["warm up"])  # one-off CUDA start-up cost stays out of the timings
    query_ids, doc_ids = list(subset.queries), list(subset.corpus)
    queries, t_q = timed(lambda: encoder.encode_queries([subset.queries[q] for q in query_ids]), device)
    docs, t_d = timed(lambda: encoder.encode_docs([subset.corpus[d] for d in doc_ids]), device)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"query_ids": query_ids, "doc_ids": doc_ids, "flat": queries.flat, "lengths": queries.lengths,
                "docs": docs, "encode_queries_s": t_q, "encode_docs_s": t_d}, path)
    return Embedded(query_ids, doc_ids, queries, docs, t_q, t_d)
