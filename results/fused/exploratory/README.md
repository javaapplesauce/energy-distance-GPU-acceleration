# Exploratory fused-kernel results — December 14, 2026

These results are **not the final trained-checkpoint/report50k performance claim**.
The study used a Colab Tesla T4, driver 580.82.07, Python 3.12.13, torch 2.10.0+cu128,
CUDA 12.8, Numba 0.66.0, Numba-CUDA 0.30.4, cuda-core 1.0.0 and NumPy 2.4.6.
Scoring is FP32, self terms FP64, TF32 disabled. Production fusion uses 128 threads.

![Exploratory results](fused_exploratory_results.png)

## What is saved here

| File | Scope |
|---|---|
| synthetic_summary.json | Visible medians for three fixed-seed, 768-dimension shapes; masks have variable valid lengths |
| synthetic_near_tie_summary.json | Direct FP64 investigation of the single long-cloud top-10 disagreement |
| public_base_initial_summary.json | Initial sequential runs, retained for transparency; do not use its tiny speedup as the main result |
| public_base_balanced_summary.json | Preferred public-model retrieval comparison: six raw wall times per backend, alternating order |
| profiler_observations.json | Selected operator/kernel observations from untimed short synthetic captures; rows overlap |
| fused_exploratory_results.png / .pdf | Figure generated from the observed summaries |

The summaries were transcribed from visible Colab output. Full microbenchmark repeats,
full equivalence reports and profiler traces are still saved in the
[live notebook runtime](https://colab.research.google.com/drive/1Rjwv42caBafMkgz0jwNqXd0nP_UKH_vx)
under `/content/energy-distance-GPU-acceleration/results/fused/`.
The combined raw archive is `/content/fused_all_experiment_results.zip`.
Automated archive download was blocked by browser security policy; manual export remains
necessary before the runtime expires. These local summaries do not replace the raw files.

## Findings

- Long synthetic post-GEMM stage: 6.3829 -> 1.6869 ms (3.78x); full cross term: 16.5358 -> 12.2524 ms (1.35x).
- Singleton and short isolated operations are slower with fusion. Launch/interop overhead matters.
- Synthetic exact top-10 agreement: 8/8, 8/8 and 15/16 queries. The one boundary swap has FP64 gap 7.41e-6 below round-off tolerance 4.16e-5; zero genuine mismatches identified.
- Public **base** DistilBERT tiny/small: all 50 top-10 lists match CPU vs fused GPU; NDCG@10 unchanged at 0.81171 / 0.67276. Direct FP64 checks sample two queries per subset.
- Balanced small retrieval: 758.84 -> 722.93 ms median (1.05x); tiny distributions overlap, so its gain is inconclusive.
- Small peak PyTorch-allocated memory: 1,511,663,104 -> 1,460,983,808 bytes. This is not total device/JIT memory. The dot matrix remains allocated.

## Measurement settings

Synthetic input shapes [B,L,d] / [C,M,d]: [8,16,768]/[64,1,768],
[8,32,768]/[64,64,768], [16,128,768]/[128,128,768]. Seed 42; valid lengths sampled
between half-length and full length. Microbenchmarks: 20 warmups and 100 repetitions,
CUDA events plus synchronized wall timing; raw dot buffers restored outside the
post-GEMM interval; fresh GEMM for full cross terms. Compilation is separate.
Synthetic retrieval: 1 warmup / 3 repetitions, query batch 8, 0.064 GB budget, k=10.

Public model: `distilbert-base-uncased`, token limit 128, committed tiny/small IDs,
50 queries x 100 / 1,000 documents. Same cached embeddings across backends. Retrieval
includes self terms, transfers and top-k, excludes encoding; batch 128, 4 GB budget,
k=min(1000, document count). Initial runs: 1 warmup / 3 repetitions. Preferred balanced
confirmation: 3 warmups / 6 repetitions per backend, AB/BA order repeated three times.
One 944.67 ms baseline small-sample outlier is retained. These data do not establish
statistical significance or generalise to the trained model and full report50k workload.

## Reproduce

Use [the Colab notebook](../../../notebooks/Fused_ED_Experiments.ipynb), or:

```bash
uv sync --group fused --group dev
uv run --group fused python scripts/benchmark_fused_synthetic.py --out results/fused/new-synthetic
uv run --group fused python scripts/diagnose_fused_synthetic.py --out results/fused/new-synthetic/near_ties.json
uv run python scripts/prepare_fused_smoke.py
uv run --group fused python scripts/check_equivalence.py --subset tiny small --sims ed-cloud --cloud-backend numba --gpu cuda:0 --skip-cpu-encode --ref-queries 2
uv run --group fused python scripts/benchmark_fused_balanced.py --out results/fused/new-public-balanced.json
```

The plotting script uses the saved exploratory summaries; run it with Matplotlib
installed (`uv run --group analysis python scripts/plot_fused_results.py`).
