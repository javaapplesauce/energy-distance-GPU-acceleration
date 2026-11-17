"""Evaluate one model on the full HotpotQA test set: 7,405 queries against all 5.23M passages.

Passages are encoded in parts that are saved as they finish, so an interrupted run resumes
where it stopped. Scoring then streams the corpus through the GPU in chunks.

    uv run python scripts/evaluate_full.py --model models/ed-lr2e-05-s100 --sim ed --device cuda:0
"""

import argparse
import json
import time

import pytrec_eval
import torch

from edgpu.data import CACHE, ROOT, load_corpus, load_qrels, load_queries
from edgpu.encode import Encoder, model_tag
from edgpu.metrics import evaluate
from edgpu.retrieve import retrieve, to_run
from edgpu.timing import device_name, env_info, timed

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--sim", choices=["ed", "cos"], required=True)
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--max-seq-len", type=int, default=128)
parser.add_argument("--k", type=int, default=1000)
parser.add_argument("--part-size", type=int, default=250_000, help="passages per saved part")
parser.add_argument("--limit-docs", type=int, default=None, help="encode only the first N passages (smoke test)")
args = parser.parse_args()

corpus = load_corpus()
if args.limit_docs:
    corpus = corpus.iloc[: args.limit_docs]
doc_ids = corpus.index.tolist()
qrels = load_qrels("test")
query_ids = sorted(qrels)
queries = load_queries()
n_docs = len(doc_ids)
print(f"{n_docs:,} passages, {len(query_ids):,} queries, model {args.model}, {device_name(args.device)}", flush=True)

name = "full" if not args.limit_docs else f"first{args.limit_docs}"
part_dir = CACHE / "emb" / f"{model_tag(args.model)}__{name}__L{args.max_seq_len}"
part_dir.mkdir(parents=True, exist_ok=True)

encoder = Encoder(args.model, args.device, args.max_seq_len)
encoder.encode_queries(["warm up"])
cloud, encode_queries_s = timed(lambda: encoder.encode_queries([queries[q] for q in query_ids]), args.device)

docs = torch.empty(n_docs, encoder.model.config.hidden_size)
encode_docs_s, encoded_now, started = 0.0, 0, time.perf_counter()
for start in range(0, n_docs, args.part_size):
    stop = min(start + args.part_size, n_docs)
    path = part_dir / f"docs-{start:08d}.pt"
    if path.exists():
        docs[start:stop] = torch.load(path)
        continue
    vecs, seconds = timed(lambda: encoder.encode_docs(corpus["doc"].iloc[start:stop].tolist()), args.device)
    torch.save(vecs, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").rename(path)  # a part only counts once it is completely written
    docs[start:stop] = vecs
    encode_docs_s += seconds
    encoded_now += stop - start
    rate = encoded_now / encode_docs_s
    print(f"encoded {stop:,}/{n_docs:,} passages | {rate:,.0f} per second | "
          f"about {(n_docs - stop) / rate / 60:.0f} min left", flush=True)

del encoder
torch.cuda.empty_cache()

timings = {}
scores, idx = retrieve(args.sim, cloud, docs, args.k, args.device, timings=timings)
run = to_run(scores, idx, query_ids, doc_ids)
metrics, metrics_s = timed(lambda: evaluate(qrels, run))
per_query = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"}).evaluate(run)

result = {
    "subset": name, "model": args.model, "sim": args.sim, "device": device_name(args.device),
    "n_queries": len(query_ids), "n_docs": n_docs, "max_seq_len": args.max_seq_len,
    "metrics": metrics,
    "seconds": {"encode_queries": encode_queries_s,
                # None when every part came from the cache, so nothing was encoded in this run
                "encode_docs": encode_docs_s if encoded_now == n_docs else None,
                "docs_per_second": encoded_now / encode_docs_s if encoded_now else None,
                "prepare": timings["prepare_s"], "score_and_topk": timings["score_s"], "metrics": metrics_s,
                "wall_clock": time.perf_counter() - started},
    "env": env_info(),
}
out = ROOT / "results" / name / model_tag(args.model)
out.mkdir(parents=True, exist_ok=True)
(out / f"{args.sim}_cuda.json").write_text(json.dumps(result, indent=2))
(out / f"{args.sim}_per_query_ndcg10.json").write_text(json.dumps({q: s["ndcg_cut_10"] for q, s in per_query.items()}))
print(f"{name} | {args.model} | {args.sim}: NDCG@1 {metrics['ndcg@1']:.5f}  @5 {metrics['ndcg@5']:.5f}  "
      f"@10 {metrics['ndcg@10']:.5f}  Recall@100 {metrics['recall@100']:.5f} | "
      f"score+topk {timings['score_s']:.1f}s", flush=True)
print("done", flush=True)
