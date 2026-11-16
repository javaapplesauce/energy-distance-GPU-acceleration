import pandas as pd
import pytest

from edgpu import data


@pytest.fixture
def fake_hotpot(monkeypatch):
    """Ten queries with two gold docs each, in a 200-document corpus with numeric string IDs."""
    qrels = {f"q{i:02d}": {str(1000 + 2 * i): 1, str(1001 + 2 * i): 1} for i in range(10)}
    corpus = pd.DataFrame({"doc": "x"}, index=[str(i) for i in range(900, 1100)])
    monkeypatch.setattr(data, "load_qrels", lambda split: qrels)
    monkeypatch.setattr(data, "load_corpus", lambda: corpus)
    return qrels


def test_gold_only_subset(fake_hotpot):
    query_ids, doc_ids = data.draw_ids("test", n_queries=4, seed=0)
    assert len(query_ids) == 4 and len(doc_ids) == 8
    assert set(doc_ids) == {d for q in query_ids for d in fake_hotpot[q]}


def test_same_seed_same_queries(fake_hotpot):
    assert data.draw_ids("test", n_queries=4, seed=0) == data.draw_ids("test", n_queries=4, seed=0)
    assert data.draw_ids("test", n_queries=4, n_docs=50, seed=0)[0] == data.draw_ids("test", n_queries=4, seed=0)[0]


def test_distractors_are_lowest_ids_in_string_order(fake_hotpot):
    query_ids, doc_ids = data.draw_ids("test", n_docs=30)
    gold = {d for q in query_ids for d in fake_hotpot[q]}
    distractors = [d for d in doc_ids if d not in gold]
    assert len(doc_ids) == 30 and gold <= set(doc_ids)
    # "1020" sorts before "900" as a string, which is the report's rule.
    assert distractors == sorted(set(map(str, range(900, 1100))) - gold)[:10]
    assert distractors[0] == "1020"


def test_query_fraction(fake_hotpot):
    query_ids, _ = data.draw_ids("dev", query_fraction=0.2, seed=42)
    assert len(query_ids) == 2
