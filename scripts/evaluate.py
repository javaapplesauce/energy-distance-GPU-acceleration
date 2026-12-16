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

For the component analysis (``docs/next_steps.md`` section 4): ``--sim`` takes several
similarities (the vectors are loaded once), ``centre`` scores by distance from the query's mean
token vector, ``--queries dev`` scores the 4,358 held-out dev questions, ``--ranks`` saves the
exact rank of every relevant passage, and ``--out-root`` keeps these runs apart from ``results/``.

    uv run python scripts/evaluate.py --subset full --queries dev --model models/ed-lr2e-05-s100 \
        --sim ed centre cos --ranks --out-root results/components --device cuda:0
"""

import argparse
import json

import pandas as pd
import torch

from edgpu.data import ROOT, SPECS, load_qrels, load_subset
from edgpu.encode import embed_full_corpus, embed_subset, model_name
from edgpu.metrics import evaluate, per_query_ndcg10
from edgpu.retrieve import retrieve, retrieve_with_ranks, to_run
from edgpu.timing import device_name, env_info, timed

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default="hotpotqa", help="BEIR dataset name; others than hotpotqa are scored in full")
parser.add_argument("--subset", default="full", choices=[*SPECS, "full"], help="HotpotQA sample, or the whole test set")
parser.add_argument("--queries", default="test", choices=["test", "dev"],
                    help="dev: HotpotQA's 4,358 held-out dev queries against the full corpus")
parser.add_argument("--model", default="distilbert-base-uncased")
parser.add_argument("--sim", choices=["ed", "cos", "centre", "ed-cloud"], nargs="+", required=True)
parser.add_argument("--device", default="cuda:1", help="device for encoding and scoring")
parser.add_argument("--max-seq-len", type=int, default=128)
parser.add_argument("--k", type=int, default=1000)
parser.add_argument("--ranks", action="store_true", help="also save the rank of every relevant passage in the whole corpus")
parser.add_argument("--out-root", default="results", help="folder under the repository root for the output")
parser.add_argument("--cloud-backend", choices=["torch", "numba"], default="torch")
parser.add_argument("--mmap-doc-clouds", action="store_true", help="file-backed FP32 document-cloud cache for limited host RAM")
args = parser.parse_args()
if args.cloud_backend != "torch":
    if args.sim != ["ed-cloud"] or not args.device.startswith("cuda"):
        parser.error("numba requires --sim ed-cloud and a CUDA device")
    if args.out_root == "results":
        args.out_root = "results/fused/evaluation"
if args.dataset != "hotpotqa" and args.subset != "full":
    parser.error("named samples exist only for hotpotqa")
if args.queries != "test" and (args.dataset != "hotpotqa" or args.subset != "full"):
    parser.error("--queries dev needs --dataset hotpotqa --subset full")
cloud_docs = "ed-cloud" in args.sim
if cloud_docs and args.subset == "full":
    parser.error("ed-cloud holds every document token vector in memory; use a named sample (--subset report50k)")
if cloud_docs and args.ranks:
    parser.error("--ranks is not available for ed-cloud")

if args.subset == "full":
    emb = embed_full_corpus(args.model, args.device, args.max_seq_len, dataset=args.dataset, queries=args.queries)
    qrels = load_qrels(args.queries, args.dataset)
    if args.queries != "test":
        qrels = {q: qrels[q] for q in emb.query_ids}
else:
    subset = load_subset(args.subset)
    emb = embed_subset(subset, args.model, args.device, args.max_seq_len, doc_clouds=cloud_docs,
                       mmap_doc_clouds=args.mmap_doc_clouds)
    qrels = subset.qrels

if args.ranks:
    gold_ids = [[d for d, s in qrels[q].items() if s >= 1] for q in emb.query_ids]
    gold = torch.full((len(gold_ids), max(map(len, gold_ids))), -1, dtype=torch.long)
    filled = torch.tensor([[c < len(ids) for c in range(gold.shape[1])] for ids in gold_ids])
    gold[filled] = torch.from_numpy(pd.Index(emb.doc_ids).get_indexer([d for ids in gold_ids for d in ids]))

name = args.subset if args.dataset == "hotpotqa" else args.dataset
if args.queries != "test":
    name += f"-{args.queries}"
out = ROOT / args.out_root / name / model_name(args.model)
out.mkdir(parents=True, exist_ok=True)
for sim in args.sim:
    timings = {}
    if args.ranks:
        scores, idx, ranks = retrieve_with_ranks(sim, emb.queries, emb.docs, gold, args.k, args.device, timings=timings)
        (out / f"{sim}_gold_ranks.json").write_text(json.dumps(
            {q: dict(zip(ids, ranks[r].tolist())) for r, (q, ids) in enumerate(zip(emb.query_ids, gold_ids))}))
    else:
        docs = emb.doc_clouds if sim == "ed-cloud" else emb.docs
        scores, idx = retrieve(sim, emb.queries, docs, args.k, args.device, timings=timings, cloud_backend=args.cloud_backend)
    run = to_run(scores, idx, emb.query_ids, emb.doc_ids)
    metrics, metrics_s = timed(lambda: evaluate(qrels, run))

    result = {
        "dataset": args.dataset, "subset": args.subset, "model": args.model, "sim": sim,
        "device": device_name(args.device), "n_queries": len(emb.query_ids), "n_docs": len(emb.doc_ids),
        "max_seq_len": args.max_seq_len, "metrics": metrics,
        "seconds": {"encode_queries": emb.encode_queries_s, "encode_docs": emb.encode_docs_s,
                    "prepare": timings["prepare_s"], "score_and_topk": timings["score_s"], "metrics": metrics_s},
        "env": env_info(), "cloud_backend": args.cloud_backend, "mmap_doc_clouds": args.mmap_doc_clouds,
    }
    if sim == "ed-cloud":  # the documents' token vectors, and the time to encode them
        result["doc_tokens"] = int(emb.doc_clouds.lengths.sum())
        result["seconds"]["encode_docs"] = emb.encode_doc_clouds_s
    if args.queries != "test":
        result["queries"] = args.queries
    (out / f"{sim}_{torch.device(args.device).type}.json").write_text(json.dumps(result, indent=2))
    (out / f"{sim}_per_query_ndcg10.json").write_text(json.dumps(per_query_ndcg10(qrels, run)))
    print(f"{name} | {args.model} | {sim} | {result['device']}: "
          f"NDCG@1 {metrics['ndcg@1']:.5f}  @5 {metrics['ndcg@5']:.5f}  @10 {metrics['ndcg@10']:.5f}  "
          f"Recall@100 {metrics['recall@100']:.5f} | score+topk {timings['score_s']:.2f}s -> {out.relative_to(ROOT)}",
          flush=True)
