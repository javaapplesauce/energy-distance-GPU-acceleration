import argparse
import json
import sys

import torch

from edgpu.data import ROOT, load_subset
from edgpu.encode import QueryCloud, embed_subset, model_name
from edgpu.metrics import evaluate
from edgpu.retrieve import retrieve, retrieve_reference, to_run
from edgpu.timing import device_name, env_info

parser = argparse.ArgumentParser()
parser.add_argument("--subset", nargs="+", required=True)
parser.add_argument("--model", default="distilbert-base-uncased")
parser.add_argument("--gpu", default="cuda:1")
parser.add_argument("--sims", nargs="+", default=["cos", "ed"], choices=["cos", "ed", "ed-cloud"])
parser.add_argument("--max-seq-len", type=int, default=128)
parser.add_argument("--ref-queries", type=int, default=None)
parser.add_argument("--skip-cpu-encode", action="store_true")
parser.add_argument("--cloud-backend", choices=["torch", "numba"], default="torch")
parser.add_argument("--mmap-doc-clouds", action="store_true")
args = parser.parse_args()
if args.cloud_backend == "numba" and (args.sims != ["ed-cloud"] or not args.gpu.startswith("cuda")):
    parser.error("numba requires --sims ed-cloud and a CUDA --gpu")
NDCG = ("ndcg@1", "ndcg@5", "ndcg@10")


def backend_for(sim, device):
    return args.cloud_backend if sim == "ed-cloud" and str(device).startswith("cuda") else "torch"


def max_abs_diff(a, b):
    return 0.0 if a is b else max(float((a[i : i + 4096] - b[i : i + 4096]).abs().max()) for i in range(0, len(a), 4096))


def dense(scores, idx):
    return torch.empty(scores.shape, dtype=torch.float64).scatter_(1, idx, scores.double())


def top10(table):
    return torch.sort(table, dim=1, descending=True, stable=True).indices[:, :10]


def compare(ref, got):
    max_diff = float((got - ref).abs().max())
    ref_top, got_top = top10(ref), top10(got)
    differs = (ref_top != got_top).any(1)
    # a swap only counts as a tie if the reference scores are closer than the path's own error
    gaps = (ref.gather(1, ref_top) - ref.gather(1, got_top)).abs().max(1).values
    real = differs & (gaps > 2 * max_diff)
    return {"max_abs_score_diff": max_diff, "queries": len(ref), "top10_identical": int((~differs).sum()),
            "top10_numerical_ties": int((differs & ~real).sum()), "top10_real_mismatches": int(real.sum())}


failed = False
for name in args.subset:
    subset = load_subset(name)
    doc_clouds = "ed-cloud" in args.sims
    gpu_emb = embed_subset(subset, args.model, args.gpu, args.max_seq_len, doc_clouds=doc_clouds,
                           mmap_doc_clouds=args.mmap_doc_clouds)
    cpu_emb = gpu_emb if args.skip_cpu_encode else embed_subset(subset, args.model, "cpu", args.max_seq_len,
                                                                doc_clouds=doc_clouds, mmap_doc_clouds=args.mmap_doc_clouds)
    n_q, n_docs = len(cpu_emb.query_ids), len(cpu_emb.doc_ids)

    n_ref = args.ref_queries or (n_q if n_q * n_docs <= 2_000_000 else 20)
    ref_idx = torch.randperm(n_q, generator=torch.Generator().manual_seed(0))[: min(n_ref, n_q)].sort().values
    k = min(1000, n_docs)

    report = {"subset": name, "model": args.model, "n_queries": n_q, "n_docs": n_docs,
              "cpu": device_name("cpu"), "gpu": device_name(args.gpu), "env": env_info(),
              "embedding_max_abs_diff_cpu_vs_gpu": {
                  "docs": max_abs_diff(cpu_emb.docs, gpu_emb.docs),
                  "query_tokens": max_abs_diff(cpu_emb.queries.flat, gpu_emb.queries.flat),
                  "doc_tokens": max_abs_diff(cpu_emb.doc_clouds.flat, gpu_emb.doc_clouds.flat)
                  if doc_clouds else None},
              "cloud_backend": args.cloud_backend, "max_seq_len": args.max_seq_len,
              "mmap_doc_clouds": args.mmap_doc_clouds, "skip_cpu_encode": args.skip_cpu_encode, "sims": {}}
    print(f"\n## {name}: {n_q:,} queries x {n_docs:,} documents, model {args.model}")
    print(f"CPU-encoded vs GPU-encoded vectors differ by at most "
          f"{report['embedding_max_abs_diff_cpu_vs_gpu']['docs']:.2e} (docs), "
          f"{report['embedding_max_abs_diff_cpu_vs_gpu']['query_tokens']:.2e} (query tokens)\n")
    print("| sim | path | NDCG@1 | NDCG@5 | NDCG@10 | max abs score diff vs reference | top-10 identical to reference |")
    print("|---|---|---|---|---|---|---|")

    notes = []
    for sim in args.sims:
        paths = {"cpu": (cpu_emb, "cpu"), "gpu": (cpu_emb, args.gpu), "gpu-e2e": (gpu_emb, args.gpu)}
        docs_of = lambda emb: emb.doc_clouds if sim == "ed-cloud" else emb.docs

        run = lambda emb, dev, queries, k: retrieve(sim, queries, docs_of(emb), k, dev, cloud_backend=backend_for(sim, dev))
        ref_table = dense(*retrieve_reference(sim, cpu_emb.queries.select(ref_idx), docs_of(cpu_emb), k=n_docs))
        checks = {p: compare(ref_table, dense(*run(emb, dev, emb.queries.select(ref_idx), n_docs)))
                  for p, (emb, dev) in paths.items()}
        tops = {p: run(emb, dev, emb.queries, k) for p, (emb, dev) in paths.items()}
        metrics = {p: evaluate(subset.qrels, to_run(*tops[p], emb.query_ids, emb.doc_ids))
                   for p, (emb, dev) in paths.items()}
        if len(ref_idx) == n_q:
            ref_s, ref_i = retrieve_reference(sim, cpu_emb.queries, docs_of(cpu_emb), k)
            metrics["reference"] = evaluate(subset.qrels, to_run(ref_s, ref_i, cpu_emb.query_ids, cpu_emb.doc_ids))

        tolerance = 2 * (checks["cpu"]["max_abs_score_diff"] + checks["gpu"]["max_abs_score_diff"])
        cpu_top, gpu_top = tops["cpu"][1][:, :10], tops["gpu"][1][:, :10]
        clouds = cpu_emb.queries.clouds()
        gaps = []
        for q in (cpu_top != gpu_top).any(1).nonzero().flatten().tolist():
            one = QueryCloud(clouds[q], cpu_emb.queries.lengths[q : q + 1])
            pick = lambda docs: cpu_emb.doc_clouds.select(docs) if sim == "ed-cloud" else cpu_emb.docs[docs]
            exact = lambda docs: dense(*retrieve_reference(sim, one, pick(docs), k=len(docs)))[0]
            gaps.append(float((exact(cpu_top[q]) - exact(gpu_top[q])).abs().max()))
        all_queries = {"queries": n_q, "top10_identical_cpu_vs_gpu": n_q - len(gaps),
                       "top10_numerical_ties": sum(g <= tolerance for g in gaps),
                       "top10_real_mismatches": sum(g > tolerance for g in gaps),
                       "largest_float64_gap_between_swapped_docs": max(gaps, default=0.0),
                       "tie_tolerance": tolerance,
                       "max_ndcg_diff_across_paths": max(max(m[x] for m in metrics.values()) -
                                                         min(m[x] for m in metrics.values()) for x in NDCG)}

        ok = (all(c["top10_real_mismatches"] == 0 for c in checks.values())
              and all_queries["top10_real_mismatches"] == 0)
        failed |= not ok
        report["sims"][sim] = {"metrics": metrics, "vs_reference": checks, "all_queries": all_queries, "pass": ok}

        for p in ("reference", "cpu", "gpu", "gpu-e2e"):
            if p not in metrics:
                continue
            m, c = metrics[p], checks.get(p)
            diff = f"{c['max_abs_score_diff']:.2e}" if c else "-"
            same = f"{c['top10_identical']}/{c['queries']}" + (
                f" ({c['top10_numerical_ties']} ties, {c['top10_real_mismatches']} real)"
                if c["top10_identical"] != c["queries"] else "") if c else "-"
            print(f"| {sim} | {p} | {m['ndcg@1']:.5f} | {m['ndcg@5']:.5f} | {m['ndcg@10']:.5f} | {diff} | {same} |")
        a = all_queries
        notes.append(f"- {sim}: **{'PASS' if ok else 'FAIL'}**. CPU and GPU top-10 identical for "
                     f"{a['top10_identical_cpu_vs_gpu']:,}/{n_q:,} queries; {a['top10_numerical_ties']} near-ties "
                     f"(exact scores at most {a['largest_float64_gap_between_swapped_docs']:.1e} apart, "
                     f"float32 round-off allows {a['tie_tolerance']:.1e}), {a['top10_real_mismatches']} real "
                     f"mismatches; largest NDCG difference between paths {a['max_ndcg_diff_across_paths']:.5f}.")
    print("\n" + "\n".join(notes))

    folder = "equivalence" if args.cloud_backend == "torch" else "fused/equivalence"
    out = ROOT / "results" / folder / f"{name}__{model_name(args.model)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwritten to {out.relative_to(ROOT)}")

sys.exit(1 if failed else 0)
