"""Evaluate one model with one similarity on a HotpotQA sample, the full HotpotQA test set,
or the test set of another BEIR dataset.

``--subset full`` scores the 7,405 test queries against all 5.23M passages (about 80 min of
encoding per model on one GPU, resumable). ``--dataset <name>`` evaluates a HotpotQA-trained
model out of domain, on that dataset's whole test set.

``--sim ed-cloud`` keeps every document as a token cloud as well. That needs every document
token vector in memory (about 2.4 GB per million tokens), so it runs on the named samples only.

    uv run python scripts/evaluate.py --subset report50k --model models/ed-lr2e-05-s100 --sim ed --device cuda:1
    uv run python scripts/evaluate.py --subset full --model models/ed-lr2e-05-s100 --sim ed --device cuda:0
    uv run python scripts/evaluate.py --dataset arguana --model models/ed-lr2e-05-s100 --sim ed
    uv run python scripts/evaluate.py --subset report50k --model models/edcloud-lr2e-05-s100 --sim ed-cloud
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
parser.add_argument("--dataset", default="hotpotqa", help="BEIR dataset name; others than hotpotqa are scored in full")
parser.add_argument("--subset", default="full", choices=[*SPECS, "full"], help="HotpotQA sample, or the whole test set")
parser.add_argument("--model", default="distilbert-base-uncased")
parser.add_argument("--sim", choices=["ed", "cos", "ed-cloud"], required=True)
parser.add_argument("--device", default="cuda:1", help="device for encoding and scoring")
parser.add_argument("--max-seq-len", type=int, default=128)
parser.add_argument("--k", type=int, default=1000)
args = parser.parse_args()
if args.dataset != "hotpotqa" and args.subset != "full":
    parser.error("named samples exist only for hotpotqa")
cloud_docs = args.sim == "ed-cloud"
if cloud_docs and args.subset == "full":
    parser.error("ed-cloud holds every document token vector in memory; use a named sample (--subset report50k)")

if args.subset == "full":
    emb = embed_full_corpus(args.model, args.device, args.max_seq_len, dataset=args.dataset)
    qrels = load_qrels("test", args.dataset)
else:
    subset = load_subset(args.subset)
    emb = embed_subset(subset, args.model, args.device, args.max_seq_len, doc_clouds=cloud_docs)
    qrels = subset.qrels

timings = {}
scores, idx = retrieve(args.sim, emb.queries, emb.doc_clouds if cloud_docs else emb.docs, args.k, args.device,
                       timings=timings)
run = to_run(scores, idx, emb.query_ids, emb.doc_ids)
metrics, metrics_s = timed(lambda: evaluate(qrels, run))

name = args.subset if args.dataset == "hotpotqa" else args.dataset
result = {
    "dataset": args.dataset, "subset": args.subset, "model": args.model, "sim": args.sim,
    "device": device_name(args.device), "n_queries": len(emb.query_ids), "n_docs": len(emb.doc_ids),
    "max_seq_len": args.max_seq_len, "metrics": metrics,
    "doc_tokens": int(emb.doc_clouds.lengths.sum()) if cloud_docs else None,
    "seconds": {"encode_queries": emb.encode_queries_s,
                "encode_docs": emb.encode_doc_clouds_s if cloud_docs else emb.encode_docs_s,
                "prepare": timings["prepare_s"], "score_and_topk": timings["score_s"], "metrics": metrics_s},
    "env": env_info(),
}
out = ROOT / "results" / name / model_name(args.model)
out.mkdir(parents=True, exist_ok=True)
(out / f"{args.sim}_{torch.device(args.device).type}.json").write_text(json.dumps(result, indent=2))
(out / f"{args.sim}_per_query_ndcg10.json").write_text(json.dumps(per_query_ndcg10(qrels, run)))
print(f"{name} | {args.model} | {args.sim} | {result['device']}: "
      f"NDCG@1 {metrics['ndcg@1']:.5f}  @5 {metrics['ndcg@5']:.5f}  @10 {metrics['ndcg@10']:.5f}  "
      f"Recall@100 {metrics['recall@100']:.5f} | score+topk {timings['score_s']:.2f}s -> {out.relative_to(ROOT)}",
      flush=True)
