"""File-backed cloud storage must preserve ordinary FP32 encoding and references."""
from types import SimpleNamespace

import torch

from edgpu.encode import Encoder, QueryCloud
from edgpu.energy import reference_scores
from edgpu.retrieve import retrieve_reference


class Tokenizer:
    pad_token_id = 0

    def __call__(self, texts, **kwargs):
        return {"input_ids": [[int(t) for t in text.split()] for text in texts]}


class Model:
    config = SimpleNamespace(hidden_size=4)

    def __call__(self, input_ids, attention_mask):
        hidden = input_ids.float()[..., None] * torch.arange(1, 5).float()
        return SimpleNamespace(last_hidden_state=hidden)


def test_file_backed_clouds_match_memory_and_reload(tmp_path):
    encoder = Encoder.__new__(Encoder)
    encoder.device, encoder.max_seq_len = torch.device("cpu"), 128
    encoder.tokenizer, encoder.model = Tokenizer(), Model()
    texts = ["2 3", "9", "1 4 5", "8 7"]
    ordinary = encoder.encode_doc_clouds(texts, batch_size=2)
    backed = encoder.encode_doc_clouds(texts, batch_size=2, storage_path=tmp_path / "flat.bin")
    assert backed.flat.dtype == torch.float32
    assert torch.equal(backed.flat, ordinary.flat)
    assert torch.equal(backed.lengths, ordinary.lengths)
    cache = tmp_path / "clouds.pt"
    torch.save({"flat": backed.flat, "lengths": backed.lengths}, cache)
    reloaded = torch.load(cache, mmap=True)
    assert torch.equal(reloaded["flat"], ordinary.flat)
    assert torch.equal(reloaded["lengths"], ordinary.lengths)
    idx = torch.tensor([3, 0, 2])
    restored = QueryCloud(reloaded["flat"], reloaded["lengths"])
    assert all(torch.equal(a, b) for a, b in zip(restored.padded(idx), ordinary.padded(idx)))


def test_document_reference_across_chunk_boundary():
    generator = torch.Generator().manual_seed(17)
    queries = [torch.randn(2, 4, generator=generator), torch.randn(3, 4, generator=generator)]
    docs = [torch.randn(1 + i % 3, 4, generator=generator) for i in range(67)]
    qc = QueryCloud(torch.cat(queries), torch.tensor([len(q) for q in queries]))
    dc = QueryCloud(torch.cat(docs), torch.tensor([len(d) for d in docs]))
    expected_s, expected_i = torch.sort(reference_scores(queries, docs), dim=1, descending=True, stable=True)
    actual_s, actual_i = retrieve_reference("ed-cloud", qc, dc, k=len(docs))
    assert torch.equal(actual_i, expected_i)
    assert torch.equal(actual_s, expected_s)
