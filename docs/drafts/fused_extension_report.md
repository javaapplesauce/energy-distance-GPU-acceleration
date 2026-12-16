# FlashAttention-inspired fusion for document-cloud energy distance

**Draft extension section for the team report.** Author: Soaiba Nuzhat. Final report50k correctness and paired timing are pending. Values marked **[PENDING: …]** must come from the completed run. Earlier timing measurements remain provisional until the full correctness gate passes.

## Research question and course connection

Can fusing the operations after matrix multiplication accelerate document-cloud energy-distance retrieval while preserving ranking quality? This extension applies the IO-aware design principle from FlashAttention [1] to the team's existing scorer. FlashAttention uses tiling to reduce transfers between GPU high-bandwidth memory and on-chip SRAM. Our implementation targets repeated reads and writes during distance conversion and averaging. It retains PyTorch's matrix multiplication and its materialized dot-product matrix, so the contribution is post-GEMM kernel fusion. It does not implement attention, online softmax, or FlashAttention's memory-complexity reduction.

## Scoring formulation and baseline

Let a query contain token vectors Q = {q₁, …, qₙ} and a document contain D = {d₁, …, dₘ}. The retrieval score is

\[
A(Q,D)=\frac{1}{nm}\sum_{i=1}^{n}\sum_{j=1}^{m}\lVert q_i-d_j\rVert_2,
\qquad S(Q,D)=B(Q)+C(D)-2A(Q,D),
\]

where B(Q) and C(D) are the corresponding average within-query and within-document pairwise distances. Higher scores rank documents earlier. The document self term C(D) affects ranking and remains in the score.

The baseline computes token dot products in FP32 and forms squared Euclidean distances using ‖qᵢ‖² + ‖dⱼ‖² − 2qᵢᵀdⱼ. Separate PyTorch operations scale the dot products, add norms, clamp negative round-off to zero, take square roots, and apply masked means over the query and document token dimensions. These operations revisit a large intermediate matrix. Our optimization hypothesis is that combining the conversion and reduction can reduce memory traffic and kernel launches. This is a targeted hypothesis supported by the operation structure and exploratory traces, rather than a claim that this stage dominates every retrieval workload.

## Fused inference kernel

The optional Numba CUDA backend assigns one block to each query-document pair. Threads traverse valid token pairs, compute their Euclidean distances from the existing dot products and norms, and accumulate FP32 partial sums. A shared-memory reduction combines these partial sums and divides by the product of valid token counts. The kernel skips padded tokens and writes one cross-term value per cloud pair. We retain the 128-thread default after exploratory comparisons with 256 threads.

The implementation uses PyTorch's current CUDA stream and includes tests for non-default streams. The FP32 GEMM, FP64 self terms with zeroed diagonals, document chunking and GPU top-k merging retain their existing behavior. The fused backend is inference-only. It changes the FP32 summation order, so mathematical equivalence does not imply bitwise equality. Direct FP64 rescoring distinguishes numerical near-ties from material ranking errors.

## Experimental setup and validation

The trained experiments use the released `edcloud-lr2e-05-s100` DistilBERT checkpoint, whose model SHA-256 is `41a0712d72a0e0abd6a274b218fe4d2c6e1469259dd84a3da647195fbf082f06`. We use the repository's fixed HotpotQA IDs: tiny has 50 queries and 100 documents, small has 50 queries and 1,000 documents, and report50k has 7,405 queries and 50,000 documents. Token length is capped at 128 and embedding dimension is 768. CPU and GPU scorers share GPU-encoded embeddings, isolating scoring from encoder differences.

The measured environment is a Colab Tesla T4 with NVIDIA driver 580.82.07, PyTorch 2.10.0+cu128, CUDA 12.8, Numba 0.66.0, Numba-CUDA 0.30.4 and cuda-core 1.0.0. Scoring uses FP32, self terms use FP64, and TF32 is disabled. Retrieval uses batches of 128 queries, a 4 GB document-chunk budget, and k = min(1000, number of documents). Before using the final run, confirm its saved environment matches these settings.

Paired retrieval measurements use three warmups and six measured runs per backend, alternating AB/BA order. Synchronized wall time includes scoring, transfers, self terms and GPU top-k. It excludes encoding, metric calculation, compilation and backup writes. We report the ratio of median PyTorch time to median fused time and retain every raw sample. Peak memory means PyTorch-allocated GPU memory, which excludes some driver and Numba/JIT allocations.

The fresh runtime passed 46 targeted GPU/storage/persistence tests in 34.19 seconds, with five expected low-occupancy warnings on tiny grids. A subsequent memory-diagnostic fix passed three targeted tests in 5.02 seconds. These checks supplement retrieval equivalence. Tiny and small use the literal FP64 reference for every query and document. Report50k uses 20 fixed, sampled reference queries against all documents and checks CPU/GPU top-10 agreement for all queries, with FP64 rescoring for changed rankings. A failed or timed-out gate remains incomplete and blocks final timing claims.

## Preliminary trained-model results

All 50 top-10 lists on tiny and small match between CPU, fused GPU and the literal FP64 reference. NDCG@10 is identical across those paths, and the maximum fused score error is 4.00 × 10⁻⁶ on tiny and 4.47 × 10⁻⁶ on small. These observations establish small-sample scoring equivalence, not a retrieval-quality advantage over cosine.

| Fixed trained-model sample | NDCG@10, CPU/fused/FP64 | Exact top-10 agreement | PyTorch median | Fused median |
|---|---:|---:|---:|---:|
| tiny, 50 × 100 | 0.98674 | 50/50 | 77.18 ms | 75.36 ms |
| small, 50 × 1,000 | 0.96547 | 50/50 | 752.11 ms | 712.84 ms |

Timing settings: T4, same trained checkpoint, token limit 128, batch 128, 4 GB budget, k = 100/1000, FP32 scoring/FP64 self terms, three warmups and six repetitions per backend, alternating AB/BA. Encoding and metrics are excluded. These timings remain provisional under the report50k gate. Tiny distributions overlap, so its apparent improvement is inconclusive. The small median ratio is 1.055×, corresponding to about 5.22% lower latency. Peak PyTorch allocation on small decreases from 1,511,663,104 to 1,460,983,808 bytes, about 3.35%. These observations come from one GPU session and do not establish a general speedup [2].

Exploratory synthetic results provide context for the fusion hypothesis. On padded shapes Q = [16,128,768] and D = [128,128,768], the post-GEMM CUDA-event median decreases from 6.3829 to 1.6869 ms (3.78×), while the complete cross term decreases from 16.5358 to 12.2524 ms (1.35×). This uses the same T4/software/FP32 setup, 128 threads, seed 42, 20 warmups and 100 repetitions. These are isolated synthetic stage measurements, not trained-model end-to-end retrieval speedups. Short workloads can be slower because launch and interop overhead outweigh the saved work [3].

## Final report50k results — placeholders

| Measure | Final value to insert |
|---|---|
| CPU/GPU/FP64 correctness gate | **[PENDING: pass/fail/incomplete and exact report]** |
| Exact top-10 agreement across 7,405 queries | **[PENDING: count/7405]** |
| FP64-explained numerical ties / real mismatches | **[PENDING: counts and tolerance]** |
| Maximum absolute score error on 20 reference queries | **[PENDING: error for each path]** |
| NDCG@10, PyTorch / fused / CPU | **[PENDING: values and maximum difference]** |
| PyTorch / fused median scoring + top-k latency | **[PENDING: seconds, six raw runs per backend]** |
| Median latency ratio and latency reduction | **[PENDING: ratio and percent]** |
| Throughput | **[PENDING: 7405 ÷ median seconds, queries/s]** |
| Peak PyTorch-allocated GPU memory | **[PENDING: baseline/fused bytes]** |
| Saved environment and ID/source hashes | **[PENDING: confirm final configuration]** |
| Final verified Drive archive | **[PENDING: archive name and SHA-256]** |

**Results paragraph to complete:** On the fixed report50k workload, the fused backend **[PENDING: passed/did not complete/failed]** the correctness gate, with **[PENDING]** real ranking mismatches and an NDCG@10 difference of **[PENDING]**. Median scoring-plus-top-k latency was **[PENDING]** seconds for PyTorch and **[PENDING]** seconds for the fused backend, giving a median ratio of **[PENDING]**. The measurements therefore **[PENDING: support/do not support]** the hypothesis that post-GEMM fusion improves retrieval latency at this scale. If validation is incomplete, report that limitation and omit a final speedup claim.

## Limitations and reproducibility

The retained dot-product matrix limits memory savings. Unchanged GEMM, self terms and transfers limit the benefit of accelerating one stage. One checkpoint, one GPU type and six repetitions provide limited evidence about generality. The extension does not test training or change retrieval representations.

Report50k's document token storage alone requires 11,286,368,256 FP32 bytes. File-backed storage and chunked FP64 reference evaluation bound host memory without changing token values or the score. The first full correctness attempt exited with signal 9 and an empty log. Inspection identified a corpus-sized subtraction in an embedding diagnostic even when both tensors were identical. The repaired diagnostic returns exact zero for the same tensor and compares distinct tensors in bounded chunks. The original status and source revision remain saved, and tiny/small equivalence is rerun before the full gate. Signal 9 is consistent with memory pressure, but an OOM kill was not independently confirmed.

The runner writes result snapshots to Google Drive after each phase and checkpoints each measured timing sample outside its timed interval. It verifies archive checksums and supports resuming completed phases with matching model/source/settings. An interruption can still lose an unfinished phase and temporary embedding cache. Code and final results belong on the extension branch [4].

## Contribution and AI-use disclosure

With AI coding assistance, Soaiba implemented the optional fused scorer and retrieval integration, established the controlled timing and FP64 validation workflow, and added persistent backups and bounded-memory cache/diagnostic support for Colab. The extension builds on the team's existing document-cloud model and retrieval pipeline. Final full-scale results remain pending. AI assistance supported implementation, debugging, output analysis and drafting. The author and team must review the code and measured evidence before submission.

## References and evidence

[1] T. Dao, D. Y. Fu, S. Ermon, A. Rudra, and C. Ré, “FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness,” NeurIPS, 2022. https://arxiv.org/abs/2205.14135

[2] Trained checkpoint T4 evidence: `results/fused/trained_t4_20261215/tiny_small_summary.json`. Includes all raw paired timing samples and the exact environment/settings.

[3] Exploratory synthetic evidence: `results/fused/exploratory/`; see the existing summary and plots. Stage timings and base-model smoke results must remain separate from the trained report50k claim.

[4] Repository: https://github.com/javaapplesauce/energy-distance-GPU-acceleration/tree/soaiba/fused-cloud-distance

Active notebook: https://colab.research.google.com/drive/1gMCTxsq0od-gj2HS7Rq4WykeqA4i9hoU

Persistent backups: https://drive.google.com/drive/u/0/folders/1AuheJcbq_6tSBuALhu3EFplRlj9s8SUA

Dashboard: **[PENDING: accessible project experiment-dashboard URL]**

## Integration note for the team

This is an extension section, not the complete six-page team report. Condense the setup already covered elsewhere, put raw samples and recovery details in the appendix/README, and keep the method, key correctness evidence, final result table and limitations in the main text. Do not submit the bracketed placeholders as completed results.
