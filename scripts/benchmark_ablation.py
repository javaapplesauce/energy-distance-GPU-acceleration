import argparse
import heapq
import json
import statistics

import torch

from edgpu.data import ROOT, load_subset
from edgpu.encode import QueryCloud, embed_subset, model_name
from edgpu.energy import energy_scores, self_term
from edgpu.metrics import evaluate
from edgpu.prior_impl import energy_distance as prior_energy_distance
from edgpu.retrieve import _doc_chunk, _keep_best, retrieve, retrieve_reference, to_run
from edgpu.timing import device_name, env_info, timed

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--subset", default="report50k")
parser.add_argument("--device", default="cuda:1")
parser.add_argument("--max-seq-len", type=int, default=128)
parser.add_argument("--repeats", type=int, default=5)
parser.add_argument("--k", type=int, default=1000)
args = parser.parse_args()

subset = load_subset(args.subset)
emb = embed_subset(subset, args.model, args.device, args.max_seq_len)
device = torch.device(args.device)
n_q, n_docs = len(emb.query_ids), len(emb.doc_ids)
k = min(args.k, n_docs)


def unsorted_batches(batch_size=128):
    # the prior evaluator takes the questions in the order they come
    batches = []
    for i in range(0, n_q, batch_size):
        idx = torch.arange(i, min(i + batch_size, n_q))
        x, mask = emb.queries.padded(idx)
        batches.append((idx.to(device), x.to(device), mask.to(device)))
    return batches


def empty_topk():
    return (torch.full((n_q, k), -torch.inf, device=device), torch.zeros((n_q, k), device=device, dtype=torch.long))


def prior_loop(gpu_topk, keep_docs=False):
    # RetrievalEvaluator.search of the prior work; gpu_topk swaps its Python heaps for a merge on the device,
    # keep_docs moves the passages to the device once instead of once per batch of questions
    chunk = 50_000
    heaps = {q: [] for q in emb.query_ids}
    best_s, best_i = empty_topk()
    chunks = [(start, emb.docs[start : start + chunk]) for start in range(0, n_docs, chunk)]
    if keep_docs:
        chunks = [(start, sub.to(device)) for start, sub in chunks]
    for idx, x, mask in unsorted_batches():
        for start, sub in chunks:
            sub = sub.to(device)
            scores = prior_energy_distance(x, sub, mask.long())
            scores[torch.isnan(scores)] = float("inf") * -1
            if gpu_topk:
                _keep_best(best_s, best_i, idx, scores, start, k)
            else:
                vals, top = torch.topk(scores, min(k + 1, scores.shape[1]), dim=1, largest=True, sorted=False)
                vals, top = vals.cpu().tolist(), top.cpu().tolist()
                for row, q in enumerate(idx.tolist()):
                    qid = emb.query_ids[q]
                    for j, score in zip(top[row], vals[row]):
                        did = emb.doc_ids[start + j]
                        if did != qid:
                            if len(heaps[qid]) < k:
                                heapq.heappush(heaps[qid], (score, did))
                            else:
                                heapq.heappushpop(heaps[qid], (score, did))
            if not keep_docs:
                sub = sub.to("cpu")
        if not keep_docs:
            torch.cuda.empty_cache()
    if gpu_topk:
        return best_s.cpu(), best_i.cpu()
    return {q: {did: s for s, did in h} for q, h in heaps.items()}


@torch.inference_mode()
def our_kernel_unsorted(budget_gb=4.0):
    # retrieve() with the questions left in their given order
    batches = [(idx, x, mask, self_term(x, mask)) for idx, x, mask in unsorted_batches()]
    rows = max(x.shape[0] * x.shape[1] for _, x, _, _ in batches)
    chunk = min(n_docs, _doc_chunk(rows, emb.docs.shape[1], budget_gb))
    best_s, best_i = empty_topk()
    for start in range(0, n_docs, chunk):
        y = emb.docs[start : start + chunk].to(device)
        y_sq = (y * y).sum(1)
        for idx, x, mask, x_self in batches:
            _keep_best(best_s, best_i, idx, energy_scores(x, mask, y, y_sq, x_self), start, k)
    return best_s.cpu(), best_i.cpu()


VARIANTS = [("prior loop", lambda: prior_loop(False), 3),
            ("+ top-k kept on the GPU", lambda: prior_loop(True), args.repeats),
            ("+ passages moved to the GPU once", lambda: prior_loop(True, True), args.repeats),
            ("+ our kernel and chunking", our_kernel_unsorted, args.repeats),
            ("+ length-sorted batches (final pipeline)", lambda: retrieve("ed", emb.queries, emb.docs, k, device), args.repeats)]

doc_index = {d: i for i, d in enumerate(emb.doc_ids)}
rows, tops = [], {}
for name, fn, repeats in VARIANTS:
    fn()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(repeats):
        out, t = timed(fn, device)
        times.append(t)
    peak = torch.cuda.max_memory_allocated(device) / 2**30
    run = out if isinstance(out, dict) else to_run(*out, emb.query_ids, emb.doc_ids)
    tops[name] = torch.tensor([[doc_index[d] for d, _ in sorted(run[q].items(), key=lambda kv: -kv[1])[:10]]
                               for q in emb.query_ids])
    rows.append({"variant": name, "total_s": statistics.median(times), "total_s_min": min(times),
                 "total_s_max": max(times), "repeats": repeats, "peak_gib": peak,
                 "ndcg@10": evaluate(subset.qrels, run)["ndcg@10"]})
    print(json.dumps(rows[-1]), flush=True)
    del out, run
    torch.cuda.empty_cache()

# a list that differs from the final pipeline's is a near-tie if the exact scores are closer than float32 round-off
check = ROOT / "results" / "equivalence" / f"{args.subset}__{model_name(args.model)}.json"
tolerance = json.loads(check.read_text())["sims"]["ed"]["all_queries"]["tie_tolerance"]
final, clouds = tops[VARIANTS[-1][0]], emb.queries.clouds()


def exact(q, docs):
    # float64 scores of the given passages, in the order given
    one = QueryCloud(clouds[q], emb.queries.lengths[q : q + 1])
    scores, order = retrieve_reference("ed", one, emb.docs[docs], k=len(docs))
    return torch.empty(len(docs), dtype=torch.float64).scatter_(0, order[0], scores[0])


for row in rows:
    top, gaps = tops[row["variant"]], []
    for q in (top != final).any(1).nonzero().flatten().tolist():
        gaps.append(float((exact(q, top[q]) - exact(q, final[q])).abs().max()))
    row.update(top10_identical_to_final=n_q - len(gaps), top10_numerical_ties=sum(g <= tolerance for g in gaps),
               top10_real_mismatches=sum(g > tolerance for g in gaps))

lengths = emb.queries.lengths
by_length = torch.sort(lengths, descending=True).values
padded = lambda ordered: sum(len(ordered[i : i + 128]) * int(ordered[i : i + 128].max()) for i in range(0, n_q, 128))
out_path = ROOT / "results" / "benchmark" / f"ablation__{args.subset}__{model_name(args.model)}.json"
out_path.write_text(json.dumps({"model": args.model, "subset": args.subset, "device": device_name(device), "k": k,
                                "n_queries": n_q, "n_docs": n_docs, "tie_tolerance": tolerance,
                                "query_tokens": int(lengths.sum()), "padded_tokens_given_order": padded(lengths),
                                "padded_tokens_sorted": padded(by_length),
                                "timing": "wall time from the encoded vectors on the host to the top-k lists on the host, "
                                          "one warm-up, median of the repeats",
                                "env": env_info(), "rows": rows}, indent=2))

print("\n| variant | time (s) | peak GPU GiB | NDCG@10 | top-10 identical to final | near-ties | real mismatches |")
print("|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['variant']} | {r['total_s']:.2f} | {r['peak_gib']:.2f} | {r['ndcg@10']:.5f} | "
          f"{r['top10_identical_to_final']:,}/{n_q:,} | {r['top10_numerical_ties']} | {r['top10_real_mismatches']} |")
