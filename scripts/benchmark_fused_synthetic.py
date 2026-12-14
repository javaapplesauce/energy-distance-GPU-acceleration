"""Exploratory, checkpoint-free synthetic timings. NOT a validated retrieval speedup.

Real-data tiny/small/report50k equivalence gates still apply before timings count as
project results. Both paths use identical FP32 inputs, matmul and self terms.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import statistics
import time

import torch

from benchmark_fused import backend_versions, source_info
from edgpu.encode import QueryCloud
from edgpu.energy import (_mean_weights, cross_term_clouds, energy_scores_clouds,
                          reference_scores)
from edgpu.fused import cross_term_clouds_fused, reduce_cloud_distances
from edgpu.retrieve import retrieve
from edgpu.timing import env_info

CASES = [("singleton", 8, 64, 16, 1), ("short", 8, 64, 32, 64),
         ("long", 16, 128, 128, 128)]


def measure(fn, device, warmup, reps, setup=lambda: None):
    for _ in range(warmup):
        setup()
        fn()
    torch.cuda.synchronize(device)
    times, wall = [], []
    for _ in range(reps):
        setup()  # in-place baseline input restored identically, outside interval
        torch.cuda.synchronize(device)
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start = time.perf_counter()
        begin.record()
        fn()
        end.record()
        end.synchronize()
        wall.append(1000 * (time.perf_counter() - start))
        times.append(begin.elapsed_time(end))
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    setup()
    fn()
    torch.cuda.synchronize(device)
    return {"raw_cuda_ms": times, "median_cuda_ms": statistics.median(times),
            "raw_wall_ms": wall, "median_wall_ms": statistics.median(wall),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "extra_peak_bytes": torch.cuda.max_memory_allocated(device) - before}


def clouds(tensor, mask):
    lengths = mask.sum(1).cpu()
    return QueryCloud(tensor[mask].cpu(), lengths)


@contextmanager
def retrieval_labels():
    """Label existing phases only during an untimed profiling run."""
    import importlib
    module = importlib.import_module("edgpu.retrieve")
    originals = {}
    def wrap(fn, label):
        def call(*args, **kwargs):
            with torch.profiler.record_function(label):
                return fn(*args, **kwargs)
        return call
    for name, label in (("_query_batches", "query_prepare"), ("_self_terms", "document_self"),
                        ("_keep_best", "topk_merge")):
        originals[name] = getattr(module, name)
        setattr(module, name, wrap(originals[name], label))
    try:
        yield
    finally:
        for name, fn in originals.items():
            setattr(module, name, fn)


def profile(fn, output, device, label):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as prof:
        with torch.profiler.record_function(label):
            fn()
        torch.cuda.synchronize(device)
    prof.export_chrome_trace(str(output))
    # Keep a readable operator table alongside the trace, outside timed regions.
    output.with_suffix(".txt").write_text(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=35))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--cases", nargs="+", choices=[c[0] for c in CASES], default=[c[0] for c in CASES])
    parser.add_argument("--retrieval-warmup", type=int, default=1)
    parser.add_argument("--retrieval-reps", type=int, default=3)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("requires a CUDA GPU")
    if args.reps < 1 or args.retrieval_reps < 1 or min(args.warmup, args.retrieval_warmup) < 0:
        parser.error("positive repetitions and nonnegative warmups required")
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    report = {"status": "exploratory synthetic only; real-data equivalence gates pending",
              "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "env": env_info(), "backend_versions": backend_versions(), **source_info(),
              "seed": 42, "dtype": "float32", "embedding_dim": 768,
              "tf32_allowed": torch.backends.cuda.matmul.allow_tf32,
              "matmul_precision": torch.get_float32_matmul_precision(), "cases": []}
    for name, b, c, length, width in CASES:
        if name not in args.cases:
            continue
        generator = torch.Generator(device=device).manual_seed(42)
        x = torch.randn(b, length, 768, generator=generator, device=device)
        y = torch.randn(c, width, 768, generator=generator, device=device)
        qlen = torch.randint(max(1, length // 2), length + 1, (b,), generator=generator, device=device)
        dlen = torch.randint(max(1, width // 2), width + 1, (c,), generator=generator, device=device)
        xm = (torch.arange(length, device=device)[None, :] < qlen[:, None]).contiguous()
        ym = (torch.arange(width, device=device)[None, :] < dlen[:, None]).contiguous()
        x.masked_fill_(~xm[:, :, None], 0)
        y.masked_fill_(~ym[:, :, None], 0)
        xf, yf = x.flatten(0, 1), y.flatten(0, 1)
        xs, ys = (xf * xf).sum(1), (yf * yf).sum(1)
        dots = xf @ yf.T
        scratch = torch.empty_like(dots)
        def torch_reduce():
            scratch.mul_(-2).add_(xs[:, None]).add_(ys[None, :]).clamp_min_(0).sqrt_()
            per_token = torch.bmm(_mean_weights(xm, x.dtype)[:, None, :], scratch.view(b, length, c * width)).squeeze(1)
            return (per_token.view(b, c, width) * _mean_weights(ym, x.dtype)).sum(2)
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        fused = cross_term_clouds_fused(x, xm, y, ym, ys)
        torch.cuda.synchronize(device)
        first_call = time.perf_counter() - start
        baseline = cross_term_clouds(x, xm, y, ym, ys)
        torch.testing.assert_close(fused, baseline, atol=1e-4, rtol=1e-5)
        # Direct FP64 reference on a small pair sample at the actual embedding dimension.
        ref = reference_scores([a[m].cpu() for a, m in zip(x[:1], xm[:1])],
                               [a[m].cpu() for a, m in zip(y[:2], ym[:2])])
        scored = energy_scores_clouds(x[:1], xm[:1], y[:2], ym[:2], cloud_backend="numba").double().cpu()
        torch.testing.assert_close(scored, ref, atol=1e-4, rtol=1e-5)
        case = {"name": name, "x_shape": list(x.shape), "y_shape": list(y.shape),
                "query_lengths": qlen.tolist(), "document_lengths": dlen.tolist(),
                "dot_buffer_bytes": dots.numel() * dots.element_size(),
                "first_call_including_compile_s": first_call,
                "cross_max_abs_diff": float((fused-baseline).abs().max()),
                "sample_score_max_abs_diff_fp64": float((scored-ref).abs().max()), "micro": {}}
        jobs = [("gemm", lambda: xf @ yf.T, lambda: None),
                ("torch_reduce", torch_reduce, lambda: scratch.copy_(dots)),
                ("torch_cross", lambda: cross_term_clouds(x, xm, y, ym, ys), lambda: None)]
        for threads in (128, 256):
            jobs += [(f"fused_reduce_{threads}", lambda t=threads: reduce_cloud_distances(scratch, xs, ys, xm, ym, threads=t), lambda: scratch.copy_(dots)),
                     (f"fused_cross_{threads}", lambda t=threads: cross_term_clouds_fused(x, xm, y, ym, ys, threads=t), lambda: None)]
        for label, fn, setup in jobs:
            case["micro"][label] = measure(fn, device, args.warmup, args.reps, setup)
        queries, docs = clouds(x, xm), clouds(y, ym)
        case["retrieval"] = {}
        tops = {}
        for backend in ("torch", "numba"):
            def retrieve_once():
                return retrieve("ed-cloud", queries, docs, k=min(10,c), device=device,
                                batch_queries=8, budget_gb=0.064, cloud_backend=backend)
            case["retrieval"][backend] = measure(retrieve_once, device, args.retrieval_warmup, args.retrieval_reps)
            tops[backend] = retrieve_once()
            # Trace only the medium workload: inspect self terms, transfers, GEMM and top-k.
            if name == "short":
                with retrieval_labels():
                    profile(retrieve_once, args.out / f"{name}_{backend}_retrieval_trace.json", device, f"retrieval_{backend}")
        case["retrieval_settings"] = {"batch_queries":8,"budget_gb":0.064,"k":min(10,c),"fused_threads":128}
        case["top10_identical_queries"] = int((tops["torch"][1] == tops["numba"][1]).all(1).sum())
        report["cases"].append(case)
        (args.out / "synthetic.json").write_text(json.dumps(report, indent=2) + "\n")
        print(name, json.dumps({k: round(v["median_cuda_ms"],4) for k,v in case["micro"].items()}), flush=True)
        del x, y, dots, scratch, fused, baseline
    print(args.out / "synthetic.json", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
