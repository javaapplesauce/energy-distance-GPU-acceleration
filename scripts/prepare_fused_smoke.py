"""Materialise existing sample IDs without loading the 5.2M-row corpus into RAM.

Only cache files are written. IDs, text joining and qrels match edgpu.data; no
sampling is performed. Intended for memory-limited Colab pipeline smoke tests.
"""
import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from edgpu.data import CACHE, SUBSET_IDS, _hf, load_queries, load_qrels


def selected_documents(path, wanted):
    selected = {}
    values = pa.array(sorted(wanted), type=pa.string())
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=["_id", "title", "text"]):
        table = pa.Table.from_batches([batch])
        keep = pc.is_in(pc.cast(table["_id"], pa.string()), value_set=values)
        for row in table.filter(keep).to_pylist():
            selected[str(row["_id"])] = ((row["title"] or "") + " " + (row["text"] or "")).strip()
        if len(selected) == len(wanted):
            break
    if wanted - selected.keys():
        raise ValueError(f"corpus missing {len(wanted - selected.keys())} requested document IDs")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subsets", nargs="+", choices=["tiny", "small", "report50k"], default=["tiny", "small"])
    args = parser.parse_args()
    samples = {name: json.loads((SUBSET_IDS / f"{name}.ids.json").read_text()) for name in args.subsets}
    wanted = {did for ids in samples.values() for did in ids["doc_ids"]}
    path = _hf("BeIR/hotpotqa", "corpus/corpus-00000-of-00001.parquet")
    docs = selected_documents(path, wanted)
    queries, qrels = load_queries(), load_qrels("test")
    for name, ids in samples.items():
        out = CACHE / "subsets" / f"{name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            print(f"{name}: existing cache retained", flush=True)
            continue
        result = {"queries": {q: queries[q] for q in ids["query_ids"]},
                  "corpus": {d: docs[d] for d in ids["doc_ids"]},
                  "qrels": {q: qrels[q] for q in ids["query_ids"]}}
        out.write_text(json.dumps(result))
        print(f"{name}: {len(result['queries'])} queries, {len(result['corpus'])} documents", flush=True)


if __name__ == "__main__":
    main()
