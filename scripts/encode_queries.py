"""Cache the token vectors of whole query sets, for the component analysis
(``docs/next_steps.md`` section 4). One file per model and query set under ``cache/emb/``.

    uv run python scripts/encode_queries.py --model distilbert-base-uncased models/ed-lr2e-05-s100 \
        --queries test dev --device cuda:1
"""

import argparse

from edgpu.encode import embed_queries, model_name

parser = argparse.ArgumentParser()
parser.add_argument("--model", nargs="+", required=True)
parser.add_argument("--queries", nargs="+", default=["test", "dev"],
                    help="test, dev (held-out part), train, or <dataset>-test for another BEIR dataset")
parser.add_argument("--device", default="cuda:1")
parser.add_argument("--max-seq-len", type=int, default=128)
args = parser.parse_args()

for model in args.model:
    for queries in args.queries:
        ids, cloud = embed_queries(model, queries, args.device, args.max_seq_len)
        print(f"{model_name(model)} | {queries}: {len(ids):,} queries, {cloud.flat.shape[0]:,} tokens", flush=True)
