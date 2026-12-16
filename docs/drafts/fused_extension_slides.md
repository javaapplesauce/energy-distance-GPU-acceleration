# Extension slides: completed evidence and limitations

Updated December 16, 2026. Saved editable deck: `page_f2a93d8289d881919532f17ca695d7d2`.

All essential results, run settings and limitations are visible on the slides. The report50k quality evaluation is complete. Full numerical validation and repeated timing are incomplete.

## 1. FlashAttention-inspired fusion for energy distance

Fusing distance conversion and masked averaging in the document-cloud scorer

Soaiba Nuzhat
Completed results and unfinished large-scale validation, December 16, 2026

github.com/javaapplesauce/energy-distance-GPU-acceleration

## 2. Fuse distance conversion and averaging

Apply FlashAttention’s IO-aware principle to document-cloud energy-distance scoring

Source: Dao et al., FlashAttention (2022), arxiv.org/abs/2205.14135; project scorer implementation

PyTorch baseline

FP32 GEMM
Token dot-product buffer

Convert dot products
to Euclidean distances

Two masked means
One score per cloud pair

→

→

Fused inference backend

Same FP32 GEMM
Same dot-product buffer

One CUDA launch: distance conversion + masked averaging
128 threads per query-document pair, shared-memory reduction

→

FP64 query/document self terms, chunking and GPU top-k remain in the scorer. The dot matrix stays allocated.

## 3. Compare both backends under the same setup

The extension isolates scoring on shared, cached GPU-encoded embeddings

Source: Trained T4 experiment summary; benchmark and equivalence scripts

| Setting | Controlled comparison |
| --- | --- |
| Hardware and software | Tesla T4; driver 580.82.07; PyTorch 2.10.0+cu128; CUDA 12.8 |
| Kernel dependencies | Numba 0.66.0; Numba-CUDA 0.30.4; cuda-core 1.0.0 |
| Model and workload | edcloud-lr2e-05-s100; HotpotQA fixed IDs; 768 features; token limit 128 |
| Precision | FP32 scoring, FP64 self terms; TF32 off; fastmath off |
| Retrieval configuration | 128-query batches; 4 GB chunk budget; top-k = min(1000, corpus size) |
| Timing protocol | Tiny/small: 3 warmups and 6 measured runs/backend, AB/BA. Report50k repeated timing: not completed. |
| Timed scope | Synchronized scoring + transfers + self terms + top-k; encoding/metrics excluded |
| Correctness gate | Tiny/small: all queries vs FP64, passed. Report50k: 20 reference queries plus all-query CPU/GPU checks, incomplete. |
| Persistence | Drive snapshots after each phase; raw timing samples saved after each measurement |

Report50k quality is complete. Full numerical validation and its dependent repeated timing are incomplete.

## 4. Trained small-data rankings are preserved

All 50 top-10 rankings match the FP64 reference on each fixed sample

Source: Trained checkpoint T4 study, December 15; tiny_small_summary.json

| Sample | NDCG@10¹ | Exact top-10 |
| --- | --- | --- |
| tiny: 50 × 100 | 0.98674 | 50/50 |
| small: 50 × 1,000 | 0.96547 | 50/50 |

Provisional timing

752.11 / 712.84 ms

PyTorch / fused, scoring + top-k
Median ratio: 1.055×
5.22% lower observed latency
Tiny timings overlap

¹ CPU, fused GPU and FP64 NDCG@10 are identical. Max fused score error: 4.00e−6 / 4.47e−6. Shared GPU encoding.

Small peak PyTorch allocation: 1.512 / 1.461 GB (3.35% lower). Driver/JIT allocations are excluded.

T4; driver 580.82.07; torch 2.10.0+cu128; CUDA 12.8; FP32 / FP64 self terms; TF32 off
Token limit 128; batch 128; 4 GB chunks; k=100/1000; 3 warmups + 6 runs/backend, AB/BA; encoding/metrics excluded

Preliminary workload-specific timing. The required report50k numerical gate did not finish.

## 5. Report50k quality matches, validation is incomplete

Completed quality evaluation: 7,405 queries against 50,000 documents

Source: recovered report50k GPU quality files, per-query NDCG files and verified school Drive status

| Measure | PyTorch GPU | Fused GPU |
| --- | --- | --- |
| NDCG@10 | 0.82076 | 0.82076 |
| Recall@100 | 0.95165 | 0.95165 |
| Per-query NDCG@10 | Reference quality values | 7,405 / 7,405 identical |
| CPU/GPU/FP64 gate | Incomplete | Incomplete |
| Repeated latency / throughput | Not completed | Not completed |
| Qualified report50k speedup | Not established | Not established |

Colab disconnected during validation. GPU reconnection now fails due to usage limits.
Last saved heartbeat: 2 h 16 min in validation. Completed quality results remain backed up.

Quality: T4, driver 580.82.07, torch 2.10+cu128 / CUDA 12.8; same model, FP32/FP64; 128 tokens; batch 128; 4 GB; k=1000
One quality pass/backend. No repeated warmup/timing protocol. Single-pass timing excluded from speedup claims.

Equal quality metrics do not establish equal scores or identical top-10 rankings.

## 6. What the extension contributes

A controlled systems study of post-GEMM fusion in the team’s document-cloud retrieval pipeline

Source: project implementation, completed evidence and documented Colab GPU access limitation

Implementation and evaluation

Soaiba Nuzhat, with AI coding assistance

Optional Numba CUDA scorer integrated with existing retrieval

FP64 correctness checks and alternating-order timing

File-backed caches and verified Drive result snapshots

Limits and follow-up

The dot-product matrix stays allocated

One checkpoint and T4 GPU limit generality

Unfinished: full report50k numerical validation and repeated timing

Next: checkpoint validation sub-stages, finish the gate, then benchmark

Completed: fused implementation, tiny/small reference checks and report50k quality. Large-scale speedup remains unestablished.

## 7. Appendix: stage gains depend on workload

Exploratory synthetic medians separate the fused stage from the complete cross term

Source: Exploratory T4 synthetic study; FlashAttention (Dao et al., 2022), arxiv.org/abs/2205.14135

Interpretation

3.78× in distance + means

1.35× in full cross term

Short inputs can be slower because launch and interop overhead matter

T4; driver 580.82.07; torch 2.10.0+cu128; CUDA 12.8; FP32; 128 threads; seed 42
Q=[16,128,768], D=[128,128,768], variable valid lengths; 20 warmups + 100 repetitions; CUDA-event timing
Post-GEMM: restore raw dots outside timing. Full cross term: fresh GEMM each repetition. Compilation excluded.

[Exploratory synthetic stage measurements. Do not use these as a trained report50k retrieval speedup.]

## Evidence files

`results/fused/submission_evidence_20261216.json` summarizes the available evidence and unfinished work. Raw recovered quality files live under `results/fused/report50k_durable_20261215/quality/`. Tiny/small raw timing and reference checks live in `results/fused/trained_t4_20261215/tiny_small_summary.json`.
