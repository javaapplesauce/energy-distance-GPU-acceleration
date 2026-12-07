"""Runtime of each stage, per subset, device and method. Run it while the GPUs are idle.

Methods
  cos       cosine on pooled vectors
  ed        our energy distance kernel (edgpu.retrieve)
  ed-cloud  the same kernel with documents kept as token clouds (not run by default)
  ed-prior  the prior work's ``energy_distance`` driven the way its evaluator drives it:
            queries in input order in batches of 128, 50,000-document chunks moved to the
            GPU per batch, top-(k+1) per chunk pushed through a Python heap

    uv run python scripts/benchmark.py --subsets tiny small report50k --devices cpu cuda:1 cuda:0
"""

import argparse
import heapq
import json
import statistics

import torch

from edgpu.data import ROOT, load_subset
from edgpu.encode import embed_subset, model_name
from edgpu.metrics import evaluate
from edgpu.prior_impl import energy_distance as prior_energy_distance
from edgpu.retrieve import retrieve, to_run
from edgpu.timing import device_name, env_info, timed

parser = argparse.ArgumentParser()
parser.add_argument("--subsets", nargs="+", default=["tiny", "small", "report50k"])
parser.add_argument("--devices", nargs="+", default=["cpu", "cuda:1", "cuda:0"])
parser.add_argument("--model", default="distilbert-base-uncased")
parser.add_argument("--methods", nargs="+", default=["cos", "ed", "ed-prior"],
                    choices=["cos", "ed", "ed-cloud", "ed-prior"])
parser.add_argument("--max-seq-len", type=int, default=128)
parser.add_argument("--repeats", type=int, default=5)
parser.add_argument("--k", type=int, default=1000)
parser.add_argument("--cpu-encode-max-docs", type=int, default=1000,
                    help="above this, the CPU rows score GPU-encoded vectors and CPU encoding is not timed")
args = parser.parse_args()


def prior_retrieve(emb, k, device, batch_size):
    """The prior evaluator's scoring loop (RetrievalEvaluator.search), timed from the first batch."""
    cloud, chunk = emb.queries, 50_000
    batches = []
    for i in range(0, len(cloud), batch_size):
        x, mask = cloud.padded(torch.arange(i, min(i + batch_size, len(cloud))))
        batches.append((x.to(device), mask.long().to(device)))  # their encode leaves these on the GPU
    chunks = [emb.docs[s : s + chunk] for s in range(0, len(emb.docs), chunk)]
    torch.cuda.reset_peak_memory_stats(device)

    def loop():
        heaps = {q: [] for q in emb.query_ids}
        for b, (x, mask) in enumerate(batches):
            for c, sub in enumerate(chunks):
                sub = sub.to(device)
                scores = prior_energy_distance(x, sub, mask)
                scores[torch.isnan(scores)] = float("inf") * -1
                vals, idx = torch.topk(scores, min(k + 1, scores.shape[1]), dim=1, largest=True, sorted=False)
                vals, idx = vals.cpu().tolist(), idx.cpu().tolist()
                for qi in range(len(x)):
                    qid = emb.query_ids[qi + b * batch_size]
                    for j, score in zip(idx[qi], vals[qi]):
                        did = emb.doc_ids[c * chunk + j]
                        if did != qid:
                            if len(heaps[qid]) < k:
                                heapq.heappush(heaps[qid], (score, did))
                            else:
                                heapq.heappushpop(heaps[qid], (score, did))
                sub = sub.to("cpu")
            torch.cuda.empty_cache()
        return {q: {did: s for s, did in h} for q, h in heaps.items()}

    return timed(loop, device)


rows = []
for name in args.subsets:
    subset = load_subset(name)
    for dev in args.devices:
        is_cpu = torch.device(dev).type == "cpu"
        cpu_encodes = is_cpu and len(subset.corpus) <= args.cpu_encode_max_docs
        encode_dev = dev if (not is_cpu or cpu_encodes) else next(d for d in args.devices if d != "cpu")
        emb = embed_subset(subset, args.model, encode_dev, args.max_seq_len, use_cache=False,
                           doc_clouds="ed-cloud" in args.methods)
        base = {"subset": name, "device": device_name(dev), "n_queries": len(emb.query_ids),
                "n_docs": len(emb.doc_ids), "query_tokens": int(emb.queries.lengths.sum()),
                "encode_queries_s": emb.encode_queries_s if (not is_cpu or cpu_encodes) else None,
                "encode_docs_s": emb.encode_docs_s if (not is_cpu or cpu_encodes) else None,
                "encode_doc_clouds_s": emb.encode_doc_clouds_s if (not is_cpu or cpu_encodes) else None,
                "doc_tokens": int(emb.doc_clouds.lengths.sum()) if emb.doc_clouds else None}
        k = min(args.k, len(emb.doc_ids))

        for sim in (m for m in ("cos", "ed", "ed-cloud") if m in args.methods):
            docs = emb.doc_clouds if sim == "ed-cloud" else emb.docs
            retrieve(sim, emb.queries, docs, k, dev)  # warm-up
            if not is_cpu:
                torch.cuda.reset_peak_memory_stats(dev)
            runs = []
            for _ in range(args.repeats):
                t = {}
                scores, idx = retrieve(sim, emb.queries, docs, k, dev, timings=t)
                runs.append(t)
            run, metrics_s = timed(lambda: evaluate(subset.qrels, to_run(scores, idx, emb.query_ids, emb.doc_ids)))
            rows.append({**base, "method": sim,
                         "prepare_s": statistics.median(r["prepare_s"] for r in runs),
                         "score_s": statistics.median(r["score_s"] for r in runs),
                         "score_s_min": min(r["score_s"] for r in runs),
                         "score_s_max": max(r["score_s"] for r in runs),
                         "metrics_s": metrics_s, "repeats": args.repeats,
                         "peak_gib": None if is_cpu else torch.cuda.max_memory_allocated(dev) / 2**30,
                         "ndcg@10": run["ndcg@10"]})
            print(json.dumps(rows[-1]), flush=True)

        if not is_cpu and "ed-prior" in args.methods:  # the prior pipeline is GPU-only
            batch_size = 128
            while True:
                try:
                    prior_retrieve(emb, k, dev, batch_size)  # warm-up, and finds a batch size that fits
                    times, run = [], None
                    for _ in range(min(args.repeats, 3)):
                        run, t = prior_retrieve(emb, k, dev, batch_size)
                        times.append(t)
                    break
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    batch_size //= 2
            rows.append({**base, "method": "ed-prior", "prepare_s": None,
                         "score_s": statistics.median(times), "score_s_min": min(times), "score_s_max": max(times),
                         "repeats": len(times), "batch_size": batch_size,
                         "peak_gib": torch.cuda.max_memory_allocated(dev) / 2**30,
                         "ndcg@10": evaluate(subset.qrels, run)["ndcg@10"]})
            print(json.dumps(rows[-1]), flush=True)
            torch.cuda.empty_cache()

out = ROOT / "results" / "benchmark" / f"{model_name(args.model)}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"model": args.model, "env": env_info(), "rows": rows}, indent=2))

fmt = lambda v, p=3: "-" if v is None else f"{v:.{p}f}"
print("\n| subset | device | method | encode queries (s) | encode docs (s) | prepare (s) | score + top-k (s) | peak GPU GiB | NDCG@10 |")
print("|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['subset']} | {r['device']} | {r['method']} | {fmt(r['encode_queries_s'], 2)} | "
          f"{fmt(r['encode_docs_s'], 2)} | {fmt(r['prepare_s'])} | {fmt(r['score_s'])} | "
          f"{fmt(r['peak_gib'], 2)} | {r['ndcg@10']:.5f} |")
