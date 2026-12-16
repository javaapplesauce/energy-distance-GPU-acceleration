# Extension slide draft

Editable deck: `page_f2a93d8289d881919532f17ca695d7d2` (FlashAttention-inspired Energy Distance Extension — Draft).

Suggested integration into the team's 10-minute talk: use the method, trained results and final report50k slides as the main extension sequence. Keep the detailed setup and synthetic study as backup slides. This is an extension supplement, not the whole team deck. All essential caveats and measurement settings are visible on the slides.

## 1. FlashAttention-inspired fusion for energy distance

Fusing distance conversion and masked averaging in the document-cloud scorer.

Soaiba Nuzhat. Draft with final report50k results pending.

Repository: https://github.com/javaapplesauce/energy-distance-GPU-acceleration

## 2. Fuse distance conversion and averaging

Apply FlashAttention's IO-aware principle to document-cloud energy-distance scoring [1].

- Baseline: FP32 GEMM produces a token dot-product buffer, separate operations convert it to Euclidean distances, and two masked means produce one result per cloud pair.
- Extension: retain the same GEMM and dot buffer, then use one CUDA launch for distance conversion and masked averaging.
- Use 128 threads per query-document pair and shared-memory reduction.
- FP64 query/document self terms, chunking and GPU top-k remain in the scorer. The dot matrix stays allocated.

## 3. Compare both backends under the same setup

- Hardware/software: Colab Tesla T4, driver 580.82.07, PyTorch 2.10.0+cu128, CUDA 12.8. Numba 0.66.0, Numba-CUDA 0.30.4, cuda-core 1.0.0.
- Trained model: edcloud-lr2e-05-s100. Fixed HotpotQA IDs, dimension 768, token limit 128. Share cached GPU-encoded embeddings across scorers.
- Precision: FP32 scoring, FP64 self terms. TF32 and fastmath off.
- Retrieval: 128-query batches, 4 GB chunk budget, k=min(1000, corpus size).
- Timing: 3 warmups and 6 measured runs/backend in alternating AB/BA order. Synchronized scoring includes transfers, self terms and top-k. Encoding/metrics are excluded.
- Correctness: tiny/small use every query vs literal FP64. Report50k uses 20 fixed FP64 reference queries against all documents plus all-query CPU/GPU top-10 checks.
- Snapshots reach Drive after every phase and every measured timing sample. A failed or timed-out gate remains incomplete.

## 4. Trained small-data rankings are preserved

| Fixed sample | NDCG@10, CPU/fused/FP64 | Exact top-10 |
|---|---:|---:|
| tiny: 50 queries × 100 documents | 0.98674 | 50/50 |
| small: 50 queries × 1,000 documents | 0.96547 | 50/50 |

Maximum fused score error: 4.00e-6 / 4.47e-6. Shared GPU encoding isolates scoring correctness.

Provisional small scoring-plus-top-k median: 752.11 / 712.84 ms, PyTorch / fused (median ratio 1.055×). Tiny timing distributions overlap.

Small peak PyTorch allocation: 1.512 / 1.461 GB, about 3.35% lower. Driver/JIT allocations are excluded.

Settings on slide: same T4/software/checkpoint as slide 3; FP32/FP64 self terms, TF32 off, token limit 128, batch 128, 4 GB chunks, k=100/1000, 3 warmups and 6 repetitions/backend, AB/BA, encoding/metrics excluded.

**[Small-data timing remains provisional until report50k correctness passes.]**

## 5. Final report50k results are pending

Fixed HotpotQA workload: 7,405 queries × 50,000 documents.

| Measure | PyTorch / reference | Fused |
|---|---|---|
| NDCG@10 | [PENDING] | [PENDING] |
| Exact top-10 agreement | [PENDING: count/7405] | [PENDING] |
| FP64 ties / real mismatches | [PENDING: counts] | [PENDING] |
| Median scoring + top-k (s) | [PENDING: 6 raw runs] | [PENDING: 6 raw runs] |
| Throughput (queries/s) | [PENDING] | [PENDING] |
| Peak PyTorch allocation (GB) | [PENDING] | [PENDING] |

Correctness gate: [PENDING]. Median latency ratio: [PENDING]. Conclusion: [PENDING: supported/inconclusive/incomplete].

Settings on slide: same T4, checkpoint, precision and token limit as slide 3; batch 128, 4 GB chunks, k=1000, 3 warmups and 6 repetitions/backend, AB/BA, encoding/metrics excluded. Retain final source/config hashes and verified Drive archive.

**[Fill only after correctness passes and all timing repetitions finish.]**

## 6. What the extension contributes

Soaiba Nuzhat, with AI coding assistance, implemented the optional Numba CUDA scorer and retrieval integration, FP64 validation and controlled paired timing, plus file-backed caches and verified Drive result snapshots.

The extension builds on the team's existing model and retrieval pipeline. The dot matrix stays allocated. Unchanged GEMM, self terms and transfers limit retrieval gains. One checkpoint and GPU type limit generality.

Future work: fuse tiled matmul with reduction and test more workloads. Full-scale conclusions remain pending.

## 7. Appendix: stage gains depend on workload

| Synthetic stage | PyTorch median | Fused median | Ratio |
|---|---:|---:|---:|
| Distance + means | 6.382864 ms | 1.686944 ms | 3.78× |
| Complete cross term | 16.535760 ms | 12.252400 ms | 1.35× |

T4, driver 580.82.07, PyTorch 2.10.0+cu128, CUDA 12.8, FP32, 128 threads, seed 42. Padded Q=[16,128,768] and D=[128,128,768], variable valid lengths. CUDA-event timing, 20 warmups and 100 repetitions. Restore raw dots outside post-GEMM timing and compute a fresh GEMM for each full cross-term repetition. Compilation excluded.

Short inputs can be slower because launch and interop overhead matter.

**[Exploratory synthetic stage measurements. These are not trained report50k retrieval speedups.]**

## Sources

[1] Dao et al., FlashAttention (2022): https://arxiv.org/abs/2205.14135

Trained measurements: `results/fused/trained_t4_20261215/tiny_small_summary.json`.
Synthetic evidence: `results/fused/exploratory/`.
Methods: `src/edgpu/fused.py`, `scripts/check_equivalence.py`, `scripts/benchmark_fused_balanced.py`.
Durable run: `scripts/run_fused_trained_report.py`, `docs/report50k_durable_restart.md`.

## Fill-in checks after the experiment

1. Verify report50k equivalence actually passed. Keep failed/incomplete status explicit.
2. Read the completed paired timing JSON and retain all six observations per backend.
3. Compute median ratio = baseline median / fused median. Latency reduction = 1 − fused median / baseline median.
4. Compute throughput = 7405 / median seconds, using the same measured scope.
5. Insert NDCG, exact agreement, numerical-tie analysis and final environment/source hashes from the corresponding reports.
6. Verify the final Drive archive receipt before replacing placeholders in this deck and the report.
