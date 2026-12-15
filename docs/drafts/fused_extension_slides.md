# Extension slide content (draft; all crucial details belong on the slides)

## Slide: Why fuse the energy-distance scorer?

- Document-cloud ED scores all query-document token pairs, then averages their distances.
- The baseline materialises a large dot-product matrix and makes several passes to transform and reduce it.
- FlashAttention connection: use IO-aware fusion to reduce intermediate memory traffic and launches.
- Scope: retain the existing matmul and dot buffer; fuse distance conversion and both masked means.

## Slide: What I implemented

- One CUDA block per query-document pair, with masked FP32 accumulation and shared-memory reduction.
- Optional Numba scoring backend; original PyTorch backend remains available for comparison.
- Preserve FP64 self terms, document chunking and GPU top-k; explicitly share PyTorch's current stream.
- Compare 128 and 256 threads per block. No training changes or approximate distances.

## Slide: Correctness evidence

- 40 targeted tests passed on a real Tesla T4; covers padding, ragged/singleton clouds, near-zero distances and FP64 reference scores.
- Non-default-stream and retrieval-chunking tests passed. Five expected tiny-grid occupancy warnings.
- Setup: Python 3.12.13; torch 2.10.0+cu128 / CUDA 12.8; driver 580.82.07; FP32 scoring / FP64 self terms.
- Numba 0.66.0, Numba-CUDA 0.30.4, cuda-core 1.0.0, NumPy 2.4.6; both paths use the same locked environment.
- Real-data equivalence and trained-model NDCG preservation remain separate validation steps.

## Slide: Measurement design and preliminary results

- Measure post-GEMM operations, complete cross term and full scoring plus top-k separately.
- Synthetic inputs: dimension 768, seed 42; singleton, short and 128-token query/document clouds.
- Microbenchmarks: 20 warmups / 100 repeats. Retrieval: 1 warmup / 3 repeats. Compilation excluded from steady state.
- Restore raw dot products outside isolated timing; compute a fresh GEMM in each complete cross-term iteration.
- Setup: Tesla T4, driver 580.82.07, torch 2.10.0+cu128 / CUDA 12.8; FP32, 128 threads. Long case: B16 C128 L128 M128 d768, variable valid lengths.
- Long synthetic cross term: 16.54 -> 12.25 ms (1.35x); distance + means: 6.38 -> 1.69 ms (3.78x), using 128 threads.
- Small synthetic inputs are slower; 256 threads improve the reduction but not the full cross term.
- One synthetic top-10 boundary swap is explained by FP64 near-tie analysis; zero genuine mismatches identified.
- Insert `results/fused/exploratory/fused_exploratory_results.png`. All speed numbers remain exploratory.

## Slide: Public-model pipeline confirmation

- Tesla T4, driver 580.82.07, torch 2.10.0+cu128 / CUDA 12.8. Public base DistilBERT, 128-token limit; fixed tiny/small HotpotQA IDs; FP32 scoring / FP64 self terms on the same T4 setup.
- Both samples: CPU/fused GPU top-10 rankings agree on 50/50 queries. NDCG@10 unchanged: tiny 0.81171; small 0.67276. FP64 reference sampled 2 queries each.
- Alternating AB/BA order, 3 warmups and 6 runs/backend; batch 128, 4 GB budget, k=100 on tiny / 1000 on small; encoding excluded.
- Small: 758.84 -> 722.93 ms median scoring + top-k (1.05x); peak PyTorch allocated memory 1.512 -> 1.461 GB. Tiny timings overlap: treat its gain as inconclusive.
- This is a base-model smoke study, not fine-tuned/report50k validation. All results are provisional.

## Slide: What remains and what we learned

- Public base-DistilBERT tiny/small smoke test checks the pipeline; it does not replicate Elton's fine-tuned model.
- Need the complete trained document-cloud checkpoint for final fixed-embedding quality and runtime comparisons.
- Fusion's benefit depends on workload, launch overhead and the fraction of time in unchanged phases.
- The dot-product matrix remains allocated, so this extension does not claim FlashAttention's memory complexity.

## Contribution statement draft

With AI coding assistance, Soaiba implemented the optional fused distance-and-masked-mean CUDA scorer, integrated
it with retrieval/evaluation, established real-T4 correctness, and ran controlled synthetic benchmarks, profiler captures, FP64 near-tie analysis,
and fixed-sample HotpotQA pipeline checks with public DistilBERT. A balanced timing
confirmation found a modest small-sample benefit; final trained-checkpoint/report50k
validation remains pending.
