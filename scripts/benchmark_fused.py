"""Paired cloud-scoring experiment; results remain provisional until equivalence gates pass.

Uses the same cached embeddings for both backends; never overwrites existing results.
"""
import argparse
import json
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import statistics
import subprocess
import time

import torch

from edgpu.data import load_subset
from edgpu.encode import embed_subset
from edgpu.energy import _mean_weights, cross_term_clouds
from edgpu.fused import cross_term_clouds_fused, reduce_cloud_distances
from edgpu.retrieve import retrieve
from edgpu.timing import env_info


def backend_versions():
    found = {}
    for package in ("numba", "numba-cuda", "llvmlite"):
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            found[package] = None
    return found


def source_info():
    root = Path(__file__).resolve().parents[1]
    if (root / ".git").exists():
        return {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True))}
    manifest = root / "colab_source_manifest.json"
    if manifest.exists():
        import hashlib
        snapshot = json.loads(manifest.read_text())
        changed = [name for name, digest in snapshot["sha256"].items()
                   if not (root / name).exists() or hashlib.sha256((root / name).read_bytes()).hexdigest() != digest]
        return {"commit": snapshot["source_commit"], "working_tree_dirty": bool(snapshot.get("uncommitted_extension", True) or changed),
                "source": "uploaded source snapshot", "snapshot_modified_files": changed}
    return {"commit": None, "working_tree_dirty": None, "source": "unknown; archive has no source manifest"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--subset", default="tiny")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, required=True, help="new output directory")
    p.add_argument("--max-seq-len", type=int, default=128)
    p.add_argument("--micro-queries", type=int, default=4)
    p.add_argument("--micro-docs", type=int, default=16)
    p.add_argument("--batch-queries", type=int, default=128)
    p.add_argument("--budget-gb", type=float, default=4)
    p.add_argument("--threads", type=int, choices=[128, 256], default=128)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--reps", type=int, default=100)
    p.add_argument("--profile-retrieval", action="store_true", help="also capture an untimed full retrieval trace")
    p.add_argument("--retrieval", action="store_true", help="also time full scoring + top-k, not encoding")
    p.add_argument("--retrieval-warmup", type=int, default=1)
    p.add_argument("--retrieval-reps", type=int, default=3)
    args = p.parse_args()
    for key in ("micro_queries", "micro_docs", "batch_queries", "reps", "retrieval_reps"):
        if getattr(args, key) < 1:
            p.error(f"{key} must be positive")
    if args.warmup < 0 or args.retrieval_warmup < 0:
        p.error("warmups cannot be negative")
    if not torch.cuda.is_available() or torch.device(args.device).type != "cuda":
        p.error("this benchmark requires a real CUDA GPU")
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    subset = load_subset(args.subset)
    emb = embed_subset(subset, args.model, args.device, args.max_seq_len, doc_clouds=True)
    x, xm = emb.queries.padded(torch.arange(min(args.micro_queries, len(emb.queries))))
    y, ym = emb.doc_clouds.padded(torch.arange(min(args.micro_docs, len(emb.doc_clouds))))
    x, xm, y, ym = [t.to(device).contiguous() for t in (x, xm, y, ym)]
    b, length, dim = x.shape
    c, width, _ = y.shape
    xf, yf = x.reshape(-1, dim), y.reshape(-1, dim)
    xs, ys = (xf * xf).sum(1), (yf * yf).sum(1)
    dots = xf @ yf.T
    scratch = torch.empty_like(dots)

    def baseline_reduce():
        scratch.mul_(-2).add_(xs[:, None]).add_(ys[None, :]).clamp_min_(0).sqrt_()
        per_token = torch.bmm(_mean_weights(xm, x.dtype)[:, None, :], scratch.view(b, length, c * width)).squeeze(1)
        return (per_token.view(b, c, width) * _mean_weights(ym, x.dtype)).sum(2)

    def fused_reduce():
        return reduce_cloud_distances(scratch, xs, ys, xm, ym, threads=args.threads)

    def measure(fn, setup=lambda: None):
        for _ in range(args.warmup):
            setup()
            fn()
        torch.cuda.synchronize(device)
        values = []
        for _ in range(args.reps):
            setup()  # restore raw dot products BEFORE timing, for BOTH backends
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            stop.record()
            stop.synchronize()
            values.append(start.elapsed_time(stop))
        return {"raw_ms": values, "median_ms": statistics.median(values)}

    torch.cuda.synchronize(device)
    start = time.perf_counter()
    fused = cross_term_clouds_fused(x, xm, y, ym, ys, threads=args.threads)
    torch.cuda.synchronize(device)
    first_call = time.perf_counter() - start
    baseline = cross_term_clouds(x, xm, y, ym, ys)
    torch.testing.assert_close(fused, baseline, atol=1e-4, rtol=1e-5)
    report = {"status": "provisional: run tiny/small/report50k equivalence before using timings",
              **source_info(),
              "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "env": env_info(), "kernel_backend_versions": backend_versions(), "gpu": torch.cuda.get_device_name(device),
              "compute_capability": torch.cuda.get_device_capability(device),
              "torch_cuda": torch.version.cuda, "dtype": "float32", "matmul_precision": torch.get_float32_matmul_precision(),
              "tf32_allowed": torch.backends.cuda.matmul.allow_tf32,
              "shapes": {"x": list(x.shape), "y": list(y.shape)},
              "first_call_including_compilation_s": first_call,
              "micro_max_abs_cross_error": float((fused - baseline).abs().max()), "micro": {}}
    for name, fn in (("torch_reduce", baseline_reduce), ("numba_reduce", fused_reduce)):
        report["micro"][name] = measure(fn, lambda: scratch.copy_(dots))
    for name, fn in (("torch_cross", lambda: cross_term_clouds(x, xm, y, ym, ys)),
                     ("numba_cross", lambda: cross_term_clouds_fused(x, xm, y, ym, ys, threads=args.threads))):
        report["micro"][name] = measure(fn)
    # Untimed traces: can inspect baseline pointwise ops, GEMM and fused launch.
    for name, fn in (("torch", lambda: cross_term_clouds(x, xm, y, ym, ys)),
                     ("numba", lambda: cross_term_clouds_fused(x, xm, y, ym, ys, threads=args.threads))):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as prof:
            with torch.profiler.record_function("edgpu.cloud.cross_term"):
                fn()
            torch.cuda.synchronize(device)
        prof.export_chrome_trace(str(args.out / f"{name}_cross_trace.json"))
    if args.retrieval or args.profile_retrieval:
        report["retrieval"] = {}
        tops = {}
        # Production backend uses its default 128 threads; don't mislabel a tuned micro test.
        report["retrieval_threads"] = 128
        for backend in ("torch", "numba"):
            def run():
                return retrieve("ed-cloud", emb.queries, emb.doc_clouds, k=min(1000, len(emb.doc_clouds)),
                                device=device, batch_queries=args.batch_queries, budget_gb=args.budget_gb,
                                cloud_backend=backend)
            for _ in range(args.retrieval_warmup):
                run()
            if args.profile_retrieval:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                       torch.profiler.ProfilerActivity.CUDA]) as prof:
                    run()
                    torch.cuda.synchronize(device)
                prof.export_chrome_trace(str(args.out / f"{backend}_retrieval_trace.json"))
            values, memory = [], []
            for _ in range(args.retrieval_reps):
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                start = time.perf_counter()
                tops[backend] = run()
                torch.cuda.synchronize(device)
                values.append(time.perf_counter() - start)
                memory.append(torch.cuda.max_memory_allocated(device))
            report["retrieval"][backend] = {"raw_s": values, "peak_allocated_bytes": memory,
                "median_s": statistics.median(values), "queries_per_s": len(emb.queries) / statistics.median(values)}
        report["top10_identical_queries"] = int((tops["torch"][1][:, :10] == tops["numba"][1][:, :10]).all(1).sum())
        report["n_queries"] = len(emb.queries)
        # Dense reference / near-tie and NDCG validation belong to check_equivalence.py.
    (args.out / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    print(args.out / "benchmark.json")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
