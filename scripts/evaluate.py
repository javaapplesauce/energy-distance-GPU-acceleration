"""Evaluate one model with one similarity on a named subset, or on the full test set.

``--subset full`` scores the 7,405 test queries against all 5.23M passages (about 80 min of
encoding per model on one GPU, resumable).

    uv run python scripts/evaluate.py --subset report50k --model models/ed-lr2e-05-s100 --sim ed --device cuda:1
    uv run python scripts/evaluate.py --subset full --model models/ed-lr2e-05-s100 --sim ed --device cuda:0
"""

import argparse
import json

import torch

from edgpu.data import ROOT, SPECS, load_qrels, load_subset
from edgpu.encode import embed_full_corpus, embed_subset, model_name
from edgpu.metrics import evaluate, per_query_ndcg10
from edgpu.retrieve import retrieve, to_run
from edgpu.timing import device_name, env_info, timed

parser = argparse.ArgumentParser()
parser.add_argument("--subset", required=True, choices=[*SPECS, "full"])
parser.add_argument("--model", default="distilbert-base-uncased")
parser.add_argument("--sim", choices=["ed", "cos"], required=True)
parser.add_argument("--device", default="cuda:1", help="device for encoding and scoring")
parser.add_argument("--max-seq-len", type=int, default=128)
parser.add_argument("--k", type=int, default=1000)
args = parser.parse_args()

if args.subset == "full":
    emb, qrels = embed_full_corpus(args.model, args.device, args.max_seq_len), load_qrels("test")
else:
    subset = load_subset(args.subset)
    emb, qrels = embed_subset(subset, args.model, args.device, args.max_seq_len), subset.qrels

timings = {}
scores, idx = retrieve(args.sim, emb.queries, emb.docs, args.k, args.device, timings=timings)
run = to_run(scores, idx, emb.query_ids, emb.doc_ids)
metrics, metrics_s = timed(lambda: evaluate(qrels, run))

result = {
    "subset": args.subset, "model": args.model, "sim": args.sim, "device": device_name(args.device),
    "n_queries": len(emb.query_ids), "n_docs": len(emb.doc_ids), "max_seq_len": args.max_seq_len,
    "metrics": metrics,
    "seconds": {"encode_queries": emb.encode_queries_s, "encode_docs": emb.encode_docs_s,
                "prepare": timings["prepare_s"], "score_and_topk": timings["score_s"], "metrics": metrics_s},
    "env": env_info(),
}
out = ROOT / "results" / args.subset / model_name(args.model)
out.mkdir(parents=True, exist_ok=True)
(out / f"{args.sim}_{torch.device(args.device).type}.json").write_text(json.dumps(result, indent=2))
(out / f"{args.sim}_per_query_ndcg10.json").write_text(json.dumps(per_query_ndcg10(qrels, run)))
print(f"{args.subset} | {args.model} | {args.sim} | {result['device']}: "
      f"NDCG@1 {metrics['ndcg@1']:.5f}  @5 {metrics['ndcg@5']:.5f}  @10 {metrics['ndcg@10']:.5f}  "
      f"Recall@100 {metrics['recall@100']:.5f} | score+topk {timings['score_s']:.2f}s -> {out.relative_to(ROOT)}",
      flush=True)
