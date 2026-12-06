import argparse

import torch

from edgpu.data import CACHE, load_qrels, load_queries
from edgpu.encode import Encoder, _cache_tag
from edgpu.svd import query_svd

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--device", default="cuda:1")
parser.add_argument("--max-seq-len", type=int, default=128)
args = parser.parse_args()

query_ids = sorted(load_qrels("test"))
texts = load_queries()
clouds = Encoder(args.model, args.device, args.max_seq_len).encode_queries([texts[q] for q in query_ids]).clouds()

out = {"model": args.model, "max_seq_len": args.max_seq_len, "query_ids": query_ids,
       "n_tokens": torch.tensor([len(c) for c in clouds])}
for variant, centre in (("uncentred", False), ("centred", True)):
    out[variant] = query_svd(clouds, k_values=5, k_vectors=2, centre=centre)

path = CACHE / "svd" / f"{_cache_tag(args.model)}__L{args.max_seq_len}.pt"
path.parent.mkdir(parents=True, exist_ok=True)
torch.save(out, path)
print(f"{len(query_ids):,} queries -> {path}")
