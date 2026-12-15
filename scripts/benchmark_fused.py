import argparse
import json
import statistics
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import torch

from edgpu.data import load_subset
from edgpu.encode import embed_subset
from edgpu.energy import _mean_weights, cross_term_clouds
from edgpu.fused import cross_term_clouds_fused, reduce_cloud_distances
from edgpu.retrieve import retrieve
from edgpu.timing import env_info

ROOT = Path(__file__).resolve().parents[1]


def source_info():
    git = lambda *a: subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()
    return {"commit": git("rev-parse", "HEAD"), "working_tree_dirty": bool(git("status", "--porcelain")),
            "kernel_backend_versions": {p: version(p) for p in ("numba", "numba-cuda", "llvmlite")}}


def profile(fn, path):
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as prof:
        fn()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(path))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--subset", default="tiny")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-seq-len", type=int, default=128)
    p.add_argument("--micro-queries", type=int, default=4)
    p.add_argument("--micro-docs", type=int, default=16)
    p.add_argument("--batch-queries", type=int, default=128)
    p.add_argument("--budget-gb", type=float, default=4)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--reps", type=int, default=100)
    p.add_argument("--profile-retrieval", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    emb = embed_subset(load_subset(args.subset), args.model, args.device, args.max_seq_len, doc_clouds=True)
    x, xm = emb.queries.padded(torch.arange(min(args.micro_queries, len(emb.queries))))
    y, ym = emb.doc_clouds.padded(torch.arange(min(args.micro_docs, len(emb.doc_clouds))))
    x, xm, y, ym = [t.to(device) for t in (x, xm, y, ym)]
    b, length, dim = x.shape
    c, width, _ = y.shape
    xf, yf = x.reshape(-1, dim), y.reshape(-1, dim)
    xs, ys = (xf * xf).sum(1), (yf * yf).sum(1)
    dots = xf @ yf.T
    scratch = torch.empty_like(dots)

    def torch_reduce():
        scratch.mul_(-2).add_(xs[:, None]).add_(ys[None, :]).clamp_min_(0).sqrt_()
        per_token = torch.bmm(_mean_weights(xm, x.dtype)[:, None, :], scratch.view(b, length, c * width)).squeeze(1)
        return (per_token.view(b, c, width) * _mean_weights(ym, x.dtype)).sum(2)

    def measure(fn, setup=lambda: None):
        for _ in range(args.warmup):
            setup()
            fn()
        torch.cuda.synchronize(device)
        values = []
        for _ in range(args.reps):
            setup()
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            stop.record()
            stop.synchronize()
            values.append(start.elapsed_time(stop))
        return {"raw_ms": values, "median_ms": statistics.median(values)}

    torch.cuda.synchronize(device)
    start = time.perf_counter()
    fused = cross_term_clouds_fused(x, xm, y, ym, ys)
    torch.cuda.synchronize(device)
    first_call = time.perf_counter() - start
    baseline = cross_term_clouds(x, xm, y, ym, ys)
    torch.testing.assert_close(fused, baseline, atol=1e-4, rtol=1e-5)
    report = {**source_info(), "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "env": env_info(), "gpu": torch.cuda.get_device_name(device),
              "compute_capability": torch.cuda.get_device_capability(device), "torch_cuda": torch.version.cuda,
              "dtype": "float32", "matmul_precision": torch.get_float32_matmul_precision(),
              "tf32_allowed": torch.backends.cuda.matmul.allow_tf32,
              "shapes": {"x": list(x.shape), "y": list(y.shape)}, "first_call_including_compilation_s": first_call,
              "micro_max_abs_cross_error": float((fused - baseline).abs().max()), "micro": {}}
    reset = lambda: scratch.copy_(dots)
    report["micro"]["torch_reduce"] = measure(torch_reduce, reset)
    report["micro"]["numba_reduce"] = measure(lambda: reduce_cloud_distances(scratch, xs, ys, xm, ym), reset)
    crosses = {"torch": lambda: cross_term_clouds(x, xm, y, ym, ys), "numba": lambda: cross_term_clouds_fused(x, xm, y, ym, ys)}
    for name, fn in crosses.items():
        report["micro"][f"{name}_cross"] = measure(fn)
        profile(fn, args.out / f"{name}_cross_trace.json")
    if args.profile_retrieval:
        for backend in ("torch", "numba"):
            run = lambda: retrieve("ed-cloud", emb.queries, emb.doc_clouds, min(1000, len(emb.doc_clouds)), device,
                                   batch_queries=args.batch_queries, budget_gb=args.budget_gb, cloud_backend=backend)
            run()
            profile(run, args.out / f"{backend}_retrieval_trace.json")
    (args.out / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    print(args.out / "benchmark.json")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
