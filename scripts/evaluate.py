"""Evaluate one model on one subset with one similarity on one device.

    uv run python scripts/evaluate.py --subset report50k --model models/ed --sim ed --device cuda:1
"""

import argparse
import json

import torch

from edgpu.data import ROOT, load_subset
from edgpu.encode import embed_subset, model_tag
from edgpu.metrics import evaluate
from edgpu.retrieve import retrieve, to_run
from edgpu.timing import device_name, env_info, timed

parser = argparse.ArgumentParser()
parser.add_argument("--subset", required=True)
parser.add_argument("--model", default="distilbert-base-uncased")
parser.add_argument("--sim", choices=["ed", "cos"], required=True)
parser.add_argument("--device", default="cuda:1", help="device for encoding and scoring")
parser.add_argument("--max-seq-len", type=int, default=128)
parser.add_argument("--k", type=int, default=1000)
args = parser.parse_args()

subset = load_subset(args.subset)
emb = embed_subset(subset, args.model, args.device, args.max_seq_len)
(scores, idx), score_s = timed(lambda: retrieve(args.sim, emb.queries, emb.docs, args.k, args.device), args.device)
metrics, metrics_s = timed(lambda: evaluate(subset.qrels, to_run(scores, idx, emb.query_ids, emb.doc_ids)))

result = {
    "subset": args.subset, "model": args.model, "sim": args.sim, "device": device_name(args.device),
    "n_queries": len(emb.query_ids), "n_docs": len(emb.doc_ids), "max_seq_len": args.max_seq_len,
    "metrics": metrics,
    "seconds": {"encode_queries": emb.encode_queries_s, "encode_docs": emb.encode_docs_s,
                "score_and_topk": score_s, "metrics": metrics_s},
    "env": env_info(),
}
out = ROOT / "results" / args.subset / model_tag(args.model) / f"{args.sim}_{torch.device(args.device).type}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=2))
print(f"{args.subset} | {args.model} | {args.sim} | {result['device']}: "
      f"NDCG@1 {metrics['ndcg@1']:.5f}  @5 {metrics['ndcg@5']:.5f}  @10 {metrics['ndcg@10']:.5f}  "
      f"Recall@100 {metrics['recall@100']:.5f} | score+topk {score_s:.2f}s -> {out.relative_to(ROOT)}")
