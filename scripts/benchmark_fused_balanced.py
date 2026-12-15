import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

from benchmark_fused import source_info
from edgpu.data import SUBSET_IDS, load_subset
from edgpu.encode import embed_subset
from edgpu.retrieve import retrieve
from edgpu.timing import env_info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--subset", nargs="+", choices=["tiny", "small", "report50k"], default=["tiny", "small"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--reps", type=int, default=6)
    parser.add_argument("--batch-queries", type=int, default=128)
    parser.add_argument("--budget-gb", type=float, default=4.0)
    parser.add_argument("--mmap-doc-clouds", action="store_true")
    args = parser.parse_args()
    torch.cuda.set_device(args.device)
    result = dict(**source_info(), env=env_info(), model=args.model, max_seq_len=128, dtype="float32", device=args.device,
                  tf32_allowed=torch.backends.cuda.matmul.allow_tf32,
                  matmul_precision=torch.get_float32_matmul_precision(), self_term_dtype="float64", threads=128,
                  encoding_included=False, mmap_doc_clouds=args.mmap_doc_clouds, batch_queries=args.batch_queries,
                  budget_gb=args.budget_gb, warmups_per_backend=args.warmup, reps_per_backend=args.reps,
                  order=f"AB,BA repeated {args.reps // 2} times", subsets=[])
    for name in args.subset:
        emb = embed_subset(load_subset(name), args.model, args.device, 128, doc_clouds=True,
                           mmap_doc_clouds=args.mmap_doc_clouds)
        k = min(1000, len(emb.doc_clouds))
        run = lambda backend: retrieve("ed-cloud", emb.queries, emb.doc_clouds, k, args.device,
                                       batch_queries=args.batch_queries, budget_gb=args.budget_gb, cloud_backend=backend)
        for _ in range(args.warmup):
            run("torch")
            run("numba")
        times, peaks, outputs, pairs = {"torch": [], "numba": []}, {"torch": [], "numba": []}, {}, []
        for rep in range(args.reps):
            # alternate the order so neither backend always runs second
            for backend in ("torch", "numba") if rep % 2 == 0 else ("numba", "torch"):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                outputs[backend] = run(backend)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                times[backend].append(elapsed)
                peaks[backend].append(torch.cuda.max_memory_allocated())
                pairs.append(dict(round=rep, backend=backend, seconds=elapsed))
        result["subsets"].append(dict(
            name=name, n_queries=len(emb.queries), n_docs=len(emb.doc_clouds), k=k,
            id_file_sha256=hashlib.sha256((SUBSET_IDS / f"{name}.ids.json").read_bytes()).hexdigest(),
            raw_s=times, peak_allocated_bytes=peaks, median_s={b: statistics.median(t) for b, t in times.items()},
            paired_order=pairs,
            top10_identical_queries=int((outputs["torch"][1][:, :10] == outputs["numba"][1][:, :10]).all(1).sum())))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
