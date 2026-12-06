import argparse

from edgpu.encode import embed_queries, model_name

parser = argparse.ArgumentParser()
parser.add_argument("--model", nargs="+", required=True)
parser.add_argument("--queries", nargs="+", default=["test", "dev"])
parser.add_argument("--device", default="cuda:1")
parser.add_argument("--max-seq-len", type=int, default=128)
args = parser.parse_args()

for model in args.model:
    for queries in args.queries:
        ids, cloud = embed_queries(model, queries, args.device, args.max_seq_len)
        print(f"{model_name(model)} | {queries}: {len(ids):,} queries, {cloud.flat.shape[0]:,} tokens", flush=True)
