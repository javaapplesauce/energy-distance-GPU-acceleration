# Fused document-cloud distance extension

Status: implementation started on `soaiba/fused-cloud-distance`. No GPU performance
claim yet. This is an inference extension, inspired by FlashAttention's IO-aware
fusion, not an implementation of attention.

## Scope and accepted changes

Keep the existing FP32 PyTorch/cuBLAS token-pair matmul. Fuse distance conversion,
clamping, square root and both masked means into one CUDA launch, producing [B,C].
Preserve FP64 self terms, document chunking, trained model, sample IDs and top-k.
The full [B*L,C*M] dot-product buffer remains allocated: do not promise major peak
memory savings. The implementation is optional (`cloud_backend="numba"`), with
PyTorch remaining the default. Training does not use the fused kernel.

A block owns one (query,document), traversing valid token pairs and reducing FP32
partial sums. Adjacent document tokens are contiguous; query-token row strides
still span all documents. Start with 128 threads; compare 256 only after correctness.
Numba uses PyTorch's current CUDA stream. No global synchronization in production.

## Day 1: validate and profile

1. On the benchmark GPU, install `uv sync --group fused --group dev`. Check GPU,
   driver, CUDA/compiler compatibility (especially driver 535 / PTX on older GPUs).
   Do not change the project's pinned torch/backend to make a speed comparison.
2. Get the existing 128-token seed-42 **document-cloud-trained** checkpoint and
   its cached embeddings. Local Mac has no CUDA; simulation only validates logic.
3. Run `uv run --group fused pytest tests/test_fused.py tests/test_energy.py`.
   Cover ragged masks, singleton documents, repeated/near-zero distances, odd sizes,
   input immutability, FP64 reference, and a non-default CUDA stream.
4. Run the equivalence gate below. Investigate genuine ranking disagreements;
   never relax tolerances merely to make the new backend pass.
5. Profile baseline cross term and full retrieval. Separate GEMM, transformations /
   means, FP64 self terms, transfers and top-k. The harness emits cross-term traces;
   add `--profile-retrieval` to capture a full trace for the complete phase breakdown.
   If fusion targets fraction f of total runtime, its ideal ceiling is 1/(1-f).
   A small f is grounds to narrow the performance claim, not change the workload.

## Day 2: paired experiment

Use identical cached embeddings for both paths; encoder time is excluded. Record
commit plus dirty status, GPU/driver, versions, dtype, TF32/backend settings, shapes,
batch size, chunk budget, token limit, warmups and all raw repeats.

Measure (a) post-GEMM conversion + means, (b) full cross term including fresh GEMM,
and (c) full retrieval including self terms, transfers and top-k. For (a), restore
the baseline's mutated dot buffer outside timing **for both paths**. For (b), each
iteration computes a fresh GEMM. Count compilation separately. Start with 20 warmups /
100 repeats for microbenchmarks; 1 warmup / 3 repeats for full retrieval.

```bash
uv run --group fused python scripts/check_equivalence.py \
  --subset tiny small report50k --sims ed-cloud --cloud-backend numba \
  --model models/edcloud-lr2e-05-s100 --gpu cuda:0 --skip-cpu-encode
uv run --group fused python scripts/benchmark_fused.py \
  --subset tiny --model models/edcloud-lr2e-05-s100 --device cuda:0 \
  --out results/fused/tiny-first --retrieval
# Repeat on small, then report50k with a new output directory each time.
```

Equivalence reports go to `results/fused/equivalence/`; original reports stay intact.
Timings are provisional until tiny, small and report50k equivalence gates pass.
The benchmark reports top-10 exact agreement; use equivalence reports for NDCG and
FP64 near-tie analysis rather than treating every reordered tie as a quality loss.

## Finish before Wednesday freeze

Produce before/after profiler evidence, runtime and memory table, NDCG@10 and
maximum score error, with a measured explanation even if speedup is small or absent.
Only choose tuning settings from small representative workloads; reserve report50k
for confirmation. Freeze results/report/slides Wednesday Dec 16; presentation is
Thursday Dec 17 at 3 p.m. GPU access and CUDA compilation have now been verified;
trained-checkpoint evaluation remains pending.

## Initial local validation record (December 14, before Colab)

Mac CPU environment: Python 3.12, torch 2.9.1, Numba 0.59.1 (available local test
runtime; not the pinned GPU environment). Simulator tests are not GPU validation.
Initial targeted run: 26 passed, 2 CUDA tests skipped, 1 existing CPU chunking test
failed. That same test also fails using the unchanged HEAD package in the same
runtime, so it is not introduced by the fused backend. Keep its original tolerance.
New CUDA tests must still run against pinned torch 2.10 on the benchmark machine.

Final extension-only local test run: **3 passed, 3 skipped** (the skipped tests require
real CUDA). Syntax compilation, benchmark CLI help and `git diff --check` passed.
Evaluation CLI execution also needs `pytrec_eval`, absent in this local test runtime;
the project already declares it. At this initial stage, GPU compilation and real-data
equivalence had not run; the subsequent Colab validation below supersedes the GPU
status. The validated implementation is saved on the extension branch.

## Real GPU validation (December 14, Google Colab)

Connected a Tesla T4 through Colab runtime version 2026.04 (Python 3.12.13,
PyTorch 2.10.0+cu128, CUDA 12.8, NVIDIA driver 580.82.07). `tests/test_fused.py tests/test_energy.py`:
**40 passed**, 5 expected small-grid occupancy warnings, 25.37 seconds. This includes
actual CUDA compilation, both block sizes, FP64 reference agreement, non-default
stream interop and retrieval chunking. It is synthetic unit validation, not the
required tiny/small/report50k real-data equivalence gate or a speed benchmark.

GPU installation exposed upstream compatibility gaps. The fused group now pins
Numba-CUDA 0.30.4, cuda-core 1.0.0 and Numba 0.66.0, with NumPy <2.5. The resolved
NumPy version is 2.4.6 (original lock: 2.5.4); both scorer backends must use the SAME
new locked environment in subsequent comparisons. PyTorch/CUDA remain unchanged.
Do not substitute the initial unconstrained CUDA dependency selection.

Live notebook: https://colab.research.google.com/drive/1Rjwv42caBafMkgz0jwNqXd0nP_UKH_vx

The trained `models/edcloud-lr2e-05-s100/` directory (including tokenizer/config) is
still needed from Elton. Neither models nor cached embeddings are tracked in Git;
embeddings can be regenerated. No real-data accuracy or speedup has been claimed.

## Exploratory studies completed (December 14; packaged December 15)

Synthetic runs and public **base** DistilBERT tiny/small pipeline checks are now complete.
See [the evidence index](../results/fused/exploratory/README.md),
[report section draft](drafts/fused_extension_report.md),
[slide content draft](drafts/fused_extension_slides.md), and
[reproducible notebook](../notebooks/Fused_ED_Experiments.ipynb).
The long synthetic stage benefits from fusion; smaller isolated operations do not.
A balanced public-model rerun shows a modest small-sample improvement, with all 50
query top-10 lists and NDCG unchanged. FP64 investigation explains the one synthetic
boundary swap. These are provisional results, not completion of the trained/report50k
quality gates. The full raw Colab archive still needs manual export; automated browser
download was blocked. The tested implementation and experiment code are on the
`soaiba/fused-cloud-distance` GitHub branch; `main` has not been modified.
