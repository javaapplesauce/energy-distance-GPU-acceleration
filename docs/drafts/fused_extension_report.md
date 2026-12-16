# FlashAttention-inspired fusion for document-cloud energy distance

**Extension section for the team report, updated December 16, 2026.** Author: Soaiba Nuzhat. The completed evidence includes synthetic benchmarks, trained tiny/small correctness and timing, and report50k retrieval quality. Report50k numerical validation and repeated timing are incomplete. All timing findings below are preliminary and specific to their measured workloads.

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

The measured environment is a Colab Tesla T4 with NVIDIA driver 580.82.07, PyTorch 2.10.0+cu128, CUDA 12.8, Numba 0.66.0, Numba-CUDA 0.30.4 and cuda-core 1.0.0. Scoring uses FP32, self terms use FP64, and TF32 is disabled. Retrieval uses batches of 128 queries, a 4 GB document-chunk budget, and k = min(1000, number of documents). The saved tiny/small and report50k quality JSONs identify this hardware/software environment. The report50k quality passes use file-backed document token caches, while the completed tiny/small paired study uses in-memory caches.

Completed tiny/small paired retrieval measurements use three warmups and six measured runs per backend, alternating AB/BA order. The same protocol was planned for report50k, but that repeated benchmark did not run. Synchronized wall time includes scoring, transfers, self terms and GPU top-k. It excludes encoding, metric calculation, compilation and backup writes. We report the ratio of median PyTorch time to median fused time and retain every raw sample. Peak memory means PyTorch-allocated GPU memory, which excludes some driver and Numba/JIT allocations.

The recovered T4 environment passed 49 targeted GPU/storage/persistence and diagnostic tests in 37.95 seconds, with five expected low-occupancy warnings on tiny grids. These checks supplement retrieval equivalence. Tiny and small use the literal FP64 reference for every query and document. Report50k uses 20 fixed, sampled reference queries against all documents and checks CPU/GPU top-10 agreement for all queries, with FP64 rescoring for changed rankings. A failed or timed-out gate remains incomplete and blocks final timing claims.

## Preliminary trained-model results

All 50 top-10 lists on tiny and small match between CPU, fused GPU and the literal FP64 reference. NDCG@10 is identical across those paths, and the maximum fused score error is 4.00 × 10⁻⁶ on tiny and 4.47 × 10⁻⁶ on small. These observations establish small-sample scoring equivalence, not a retrieval-quality advantage over cosine.

| Fixed trained-model sample | NDCG@10, CPU/fused/FP64 | Exact top-10 agreement | PyTorch median | Fused median |
|---|---:|---:|---:|---:|
| tiny, 50 × 100 | 0.98674 | 50/50 | 77.18 ms | 75.36 ms |
| small, 50 × 1,000 | 0.96547 | 50/50 | 752.11 ms | 712.84 ms |

Timing settings: T4, same trained checkpoint, token limit 128, batch 128, 4 GB budget, k = 100/1000, FP32 scoring/FP64 self terms, three warmups and six repetitions per backend, alternating AB/BA. Encoding and metrics are excluded. These timings remain provisional under the report50k gate. Tiny distributions overlap, so its apparent improvement is inconclusive. The small median ratio is 1.055×, corresponding to about 5.22% lower latency. Peak PyTorch allocation on small decreases from 1,511,663,104 to 1,460,983,808 bytes, about 3.35%. These observations come from one GPU session and do not establish a general speedup [2].

Exploratory synthetic results provide context for the fusion hypothesis. On padded shapes Q = [16,128,768] and D = [128,128,768], the post-GEMM CUDA-event median decreases from 6.3829 to 1.6869 ms (3.78×), while the complete cross term decreases from 16.5358 to 12.2524 ms (1.35×). This uses the same T4/software/FP32 setup, 128 threads, seed 42, 20 warmups and 100 repetitions. These are isolated synthetic stage measurements, not trained-model end-to-end retrieval speedups. Short workloads can be slower because launch and interop overhead outweigh the saved work [3].

## Completed report50k quality evaluation

Both GPU backends completed evaluation on the fixed 7,405-query, 50,000-document HotpotQA workload using the same trained checkpoint and cached embeddings. All 15 reported aggregate metrics match at the precision recorded by the evaluator. Direct comparison of the saved per-query files also finds identical NDCG@10 values for all 7,405 queries (maximum difference 0.0).

| Completed quality measure | PyTorch baseline | Fused Numba GPU |
|---|---:|---:|
| NDCG@10 | 0.82076 | 0.82076 |
| Recall@10 | 0.85618 | 0.85618 |
| Recall@100 | 0.95165 | 0.95165 |
| Per-query NDCG@10 agreement | 7,405/7,405 identical between backends | Maximum difference 0.0 |

Quality-pass settings: Tesla T4, driver 580.82.07, PyTorch 2.10.0+cu128 / CUDA 12.8, Numba CUDA backend versus PyTorch, FP32 scoring and FP64 self terms, token limit 128, query batch 128, 4 GB chunks, k=1000, shared cached embeddings, one evaluation pass per backend. These quality passes did not use a warmup/repetition latency protocol. Encoding and metric calculation are separate from the recorded scoring stage. The saved quality-pass timings are excluded from speedup claims because they are single, unbalanced measurements [5].

Identical quality metrics, including per-query NDCG, do not prove identical score tables or top-10 document lists. Documents can change order without changing relevance-based metrics. We therefore report preserved measured retrieval quality separately from numerical equivalence.

## What we could not finish

| Planned experiment or conclusion | Submission status and consequence |
|---|---|
| Report50k CPU/GPU/FP64 numerical validation | **Incomplete.** No completed report establishes the reference score errors, exact ranking-agreement counts, or FP64-explained ties at this scale. |
| Repeated report50k scoring-plus-top-k benchmark | **Not completed.** The runner blocks this phase until numerical validation passes. No qualified large-scale median, speedup, throughput or peak-memory comparison is available. |
| General performance conclusion | **Limited.** Small and synthetic workloads show preliminary gains. Report50k supports equal measured retrieval quality, but large-scale numerical equivalence and speedup remain unestablished. |

The first large correctness attempt stopped with signal 9. A bounded-memory diagnostic repair addressed a corpus-sized temporary subtraction. A later attempt reached the supervisor's one-hour timeout. We removed that timeout and restarted from verified Drive backups without a chat-window cutoff. The last saved heartbeat on December 16 at 05:40 Eastern records 8,167 seconds (about 2 hours 16 minutes) in the CPU/FP64 phase. By the subsequent check, Colab had disconnected and refused a GPU connection because of usage limits. No completed validation report or repeated benchmark was available. This is an incomplete experiment, not evidence of a numerical failure or a pass [6].

The measured conclusion is therefore: post-GEMM fusion preserves FP64 reference rankings on tiny/small, reduces the observed small-workload median latency by about 5.22%, and preserves reported retrieval quality on report50k. The timing findings remain preliminary because the required report50k correctness gate did not finish. Further work should checkpoint validation sub-stages or individual reference queries, complete that gate on an available GPU, and then run the balanced repeated benchmark before making a large-scale speedup claim.

## Limitations and reproducibility

The retained dot-product matrix limits memory savings. Unchanged GEMM, self terms and transfers limit the benefit of accelerating one stage. One checkpoint, one GPU type and six repetitions provide limited evidence about generality. The extension does not test training or change retrieval representations.

Report50k's document token storage alone requires 11,286,368,256 FP32 bytes. File-backed storage and chunked FP64 reference evaluation bound host memory without changing token values or the score. The first full correctness attempt exited with signal 9 and an empty log. Inspection identified a corpus-sized subtraction in an embedding diagnostic even when both tensors were identical. The repaired diagnostic returns exact zero for the same tensor and compares distinct tensors in bounded chunks. The original status and source revision remain saved, and tiny/small equivalence is rerun before the full gate. Signal 9 is consistent with memory pressure, but an OOM kill was not independently confirmed.

The runner writes result snapshots to Google Drive after each phase and checkpoints each measured timing sample outside its timed interval. It verifies archive checksums and supports resuming completed phases with matching model/source/settings. An interruption can still lose an unfinished phase and temporary embedding cache. Code and final results belong on the extension branch [4].

## Contribution and AI-use disclosure

With AI coding assistance, Soaiba implemented the optional fused scorer and retrieval integration, established the controlled timing and FP64 validation workflow, and added persistent backups and bounded-memory cache/diagnostic support for Colab. The extension builds on the team's existing document-cloud model and retrieval pipeline. Full-scale retrieval quality is measured, while numerical validation and balanced timing remain incomplete. AI assistance supported implementation, debugging, output analysis and drafting. The author and team must review the code and measured evidence before submission.

## References and evidence

[1] T. Dao, D. Y. Fu, S. Ermon, A. Rudra, and C. Ré, “FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness,” NeurIPS, 2022. https://arxiv.org/abs/2205.14135

[2] Trained checkpoint T4 evidence: `results/fused/trained_t4_20261215/tiny_small_summary.json`. Includes all raw paired timing samples and the exact environment/settings.

[3] Exploratory synthetic evidence: `results/fused/exploratory/`; see the existing summary and plots. Stage timings and base-model smoke results must remain separate from the trained report50k claim.

[4] Repository: https://github.com/javaapplesauce/energy-distance-GPU-acceleration/tree/soaiba/fused-cloud-distance

Recovery notebook (Columbia account): https://colab.research.google.com/drive/1H_LRjFpoVvmyqNrjNpv2toBqZzfnN9ZQ?authuser=1

Verified school-account backups: https://drive.google.com/drive/folders/10tZR-dobnQvAljELWdeurqe4nUD0ks2u

Project dashboard (public access still requires verification): https://forge.coreweave.com/wandb/rjl2194-columbia-university/energy-distance-gpu

[5] Recovered raw quality results: `results/fused/report50k_durable_20261215/quality/{torch,numba}/report50k/edcloud-lr2e-05-s100/ed-cloud_cuda.json` and `ed-cloud_per_query_ndcg10.json`. Source archive SHA-256: `666769146cacefb0f9637c32a23ab7800350c6de680747eb223c972d1a04b25c`. All 15 aggregate metrics and all 7,405 per-query NDCG@10 entries match.

[6] Independently read school Drive receipts: last heartbeat `cpu_fp64_equivalence`, elapsed 8,167 s, modified `2026-12-16T10:40:59.400Z`; latest snapshot remains `cpu_fp64_equivalence-started-e503b24d8a324b8692b90d3d12678784.zip`, SHA-256 `0df117071660a4c6a488d0e285fc80aee7f79d63a0910206143d3cc5e8984e67`. Colab displayed a GPU usage-limit error at the subsequent status check.

## Integration note for the team

This is an extension section, not the complete six-page team report. Condense the setup already covered elsewhere, put raw samples and recovery details in the appendix/README, and keep the method, completed quality/correctness evidence and explicit limitations in the main text. The matching LaTeX section is ready to incorporate into the team report. Team-level contributions and dashboard publication still require review.
