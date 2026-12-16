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


def test_embed_uses_raw_cloud_cache_without_full_tensor_serialisation(tmp_path, monkeypatch):
    import edgpu.encode as encoding
    import pytest

    monkeypatch.setattr(encoding, 'CACHE', tmp_path)
    encoder = Encoder.__new__(Encoder)
    encoder.device, encoder.max_seq_len = torch.device('cpu'), 128
    encoder.tokenizer, encoder.model = Tokenizer(), Model()
    encoder.encode_queries = lambda texts: QueryCloud(torch.ones(1, 4), torch.ones(1, dtype=torch.long))
    monkeypatch.setattr(encoding, 'Encoder', lambda *args: encoder)
    texts = {'a': '2 3', 'b': '9', 'c': '1 4 5'}
    subset = SimpleNamespace(name='fixed', queries={'q': '2'}, corpus=texts)
    folder = tmp_path / 'emb'
    folder.mkdir()
    torch.save({'query_ids': ['q'], 'doc_ids': list(texts), 'flat': torch.ones(1, 4),
                'lengths': torch.ones(1, dtype=torch.long), 'docs': torch.zeros(3, 4),
                'encode_queries_s': 0., 'encode_docs_s': 0.}, folder / 'fake__fixed__cpu__L128.pt')
    expected = encoder.encode_doc_clouds(list(texts.values()))
    actual = encoding.embed_subset(subset, 'fake', 'cpu', doc_clouds=True, mmap_doc_clouds=True)
    assert torch.equal(actual.doc_clouds.flat, expected.flat)
    metadata = next(folder.glob('*.mmap.pt'))
    saved = torch.load(metadata)
    assert 'flat' not in saved
    assert saved['flat_shape'] == list(expected.flat.shape)
    backing = metadata.with_name(saved['flat_file'])
    assert backing.stat().st_size == expected.flat.numel() * 4
    assert not list(folder.glob('*.tmp'))
    monkeypatch.setattr(encoding, 'Encoder', lambda *args: pytest.fail('cached vectors must not be re-encoded'))
    restored = encoding.embed_subset(subset, 'fake', 'cpu', doc_clouds=True, mmap_doc_clouds=True)
    assert torch.equal(restored.doc_clouds.flat, expected.flat)
    backing.write_bytes(b'bad')
    with pytest.raises(ValueError, match='unexpected size'):
        encoding.embed_subset(subset, 'fake', 'cpu', doc_clouds=True, mmap_doc_clouds=True)
