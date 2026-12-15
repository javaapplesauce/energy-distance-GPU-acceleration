# IO-aware fusion for document-cloud energy distance (draft)

## Motivation and relation to the course

Document-cloud energy distance compares every query token with every document token.
The cross term is A(Q,D) = sum(i,j) ||q_i-d_j|| / (n_Q n_D); the retrieval score is
B(Q)+C(D)-2A(Q,D). The document self term C(D) affects ranking and is retained.
The expensive cross term creates a token-pair matrix through FP32 matrix multiplication.
The baseline then converts this matrix to Euclidean distances through separate
scale, norm-addition, clamp and square-root operations, before applying two masked means.

FlashAttention motivates our extension through its IO-aware design: avoid unnecessary
movement of large intermediates between GPU memory and on-chip storage. Our kernel
consumes the existing dot-product matrix, transforms each valid entry, and accumulates
one mean distance per query-document pair in a single launch. This is an application
of the fusion principle, not an implementation of attention or online softmax.
Unlike FlashAttention, this initial extension still materialises the full dot matrix.

Reference: Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with
IO-Awareness*, NeurIPS 2022, https://arxiv.org/abs/2205.14135.

## Implementation

One CUDA block owns each query-document pair. Threads traverse its token pairs,
accumulate FP32 partial sums, combine them in shared memory, and divide by the product
of valid token counts. Padded entries are skipped. Block sizes 128 and 256 are compared.
The GEMM remains PyTorch/cuBLAS. Query and document self terms remain FP64 with zero
diagonals. Chunking and GPU top-k merging remain unchanged. The optional Numba backend
uses PyTorch's current CUDA stream, including non-default streams; the original
PyTorch scorer is the default and training does not use the fused inference kernel.

## Correctness and environment

On December 14, 40 targeted tests passed on a Tesla T4 (compute capability 7.5),
NVIDIA driver 580.82.07, Python 3.12.13, torch 2.10.0+cu128 / CUDA 12.8, Numba 0.66.0,
Numba-CUDA 0.30.4, cuda-core 1.0.0 and NumPy 2.4.6. Tests include masked ragged clouds,
singletons, repeated and near-identical vectors, direct FP64 reference checks,
non-default stream ordering and retrieval chunking. The five warnings indicate
expected low occupancy for deliberately tiny unit-test grids.

GPU testing uncovered incompatible upstream dependency combinations; the tested
versions are locked. Both backends must be rerun in the same environment. These
unit tests establish synthetic correctness, not the complete real-data equivalence
or retrieval-quality claim. See results/fused/validation/t4_unit_tests.json.

## Experimental design

The exploratory synthetic study uses dimension 768 and fixed seed 42, with singleton,
short and 128-token clouds. It separates post-GEMM reduction, complete cross-term
computation and scoring-plus-top-k. Each post-GEMM repeat restores the raw dot buffer
outside the interval for both paths; each full cross-term repeat computes a fresh
GEMM. Short measurements use 20 warmups and 100 repeats; retrieval uses 1 warmup and
3 repeats. CUDA-event and synchronized wall times, raw measurements, memory and
untimed profiler traces are recorded. Compilation is measured separately from
steady-state timing. Retrieval includes FP64 self terms and transfers but excludes
encoding. Timing samples are exploratory until tiny/small/report50k equivalence gates
pass; they are not a project headline speedup.

A separate public DistilBERT smoke test checks the HotpotQA data/encoding/scoring
pipeline on the existing tiny/small IDs. This base model has not been fine-tuned for
document-cloud ED. Its metrics diagnose the pipeline; they cannot be compared as
replications of the trained model's quality. A streaming corpus loader preserves the
original IDs, qrels, text concatenation and order while bounding host RAM usage.

## Exploratory results and interpretation

These are measurements from one Colab T4, not a validated trained-model/report50k
claim. The 128-thread production configuration gives the following CUDA-event medians.
Shapes are [queries,query tokens,dimension] and [documents,document tokens,dimension].

| Synthetic shapes | Distance + means: torch / fused (ms) | Full cross term: torch / fused (ms) |
|---|---:|---:|
| [8,16,768] / [64,1,768] | 0.2579 / 0.6580 | 0.3279 / 0.8829 |
| [8,32,768] / [64,64,768] | 0.2601 / 0.6576 | 0.8335 / 0.8732 |
| [16,128,768] / [128,128,768] | 6.3829 / 1.6869 | 16.5358 / 12.2524 |

The largest cross term improves 1.35x; its post-GEMM stage improves 3.78x. The
singleton and short isolated operations are slower. With 256 threads, the long
post-GEMM stage falls further to 1.4872 ms, but the complete cross term is 12.4161 ms,
slightly slower than 128 threads. We retain the original 128-thread default.
The long synthetic retrieval has one changed top-10 boundary (15/16 exact matches).
Direct FP64 rescoring finds a 7.41e-6 gap between the swapped documents, below the
4.16e-5 combined round-off tolerance; no genuine mismatch is identified.

Public base-model pipeline checks preserve top-10 rankings on all 50 queries in each
sample. NDCG@10 is 0.81171 on tiny (100 documents) and 0.67276 on small (1,000 documents),
identical between CPU and fused GPU. Direct FP64 checks sampled two queries per sample;
maximum fused score error is 4.00e-6 and 5.34e-6 respectively. These are public base
DistilBERT results, not fine-tuned ED quality or a comparison against cosine.

An initial sequential run suggested a larger tiny-sample improvement, but its baseline
was still warming. We therefore use a separate confirmation with three warmups per
backend, six measurements each, and alternating AB/BA order. Both paths use 128-query
batches, a 4 GB chunk budget, token limit 128, k=min(1000, corpus size), and the same
cached embeddings. Encoding is excluded; self terms, transfers and top-k are included.

| Public base model | PyTorch median wall time | Fused median wall time | Top-10 agreement |
|---|---:|---:|---:|
| tiny: 50 queries x 100 docs | 74.03 ms | 71.10 ms | 50/50 |
| small: 50 queries x 1,000 docs | 758.84 ms | 722.93 ms | 50/50 |

The small-sample median ratio is 1.05x; the tiny distributions overlap, so its gain is
inconclusive. The small PyTorch run includes one 944.67 ms outlier, retained in the raw
records. Six repetitions on one cloud instance do not establish a general speedup.
Peak PyTorch-allocated GPU memory on small decreases from 1,511,663,104 to 1,460,983,808
bytes (about 3.35%); it does not measure all driver/JIT memory. Synthetic retrieval
peak allocations are unchanged. The retained dot matrix limits memory savings.

Untimed short-workload traces show about 3.42 ms in FP64 GEMM kernels and 2.48 ms in
host-to-device copies on the baseline. The fused CUDA kernel itself takes about
32.8 microseconds in that capture, while isolated wrapper-inclusive timing is much
larger. This supports investigating Python/interop launch overhead for small inputs.
Profile annotations, operators and kernel rows overlap and must not be summed.
The unchanged self terms, transfers and GEMM explain why stage gains do not translate
into equally large retrieval gains.

Figure: `results/fused/exploratory/fused_exploratory_results.png`.
Visible-result summaries and the six-run confirmation samples are committed under
`results/fused/exploratory/`. Full microbenchmark repeats and raw traces remain in
Colab; browser policy blocked automated archive download. The old runtime subsequently disconnected; raw archive availability is unconfirmed.
The saved notebook output and committed visible-result summaries preserve the reported observations.

## Trained checkpoint continuation (December 15)

The primary seed checkpoint `edcloud-lr2e-05-s100` was obtained from the private
GitHub release `edcloud-models-s100`. Its archive SHA-256 matches the release
digest, and the model hash matches between the local checkout and Colab.
On a fresh T4 session (same software/dtype settings above), full FP64 reference
checks over **all 50 queries and every document** passed on tiny and small.
CPU and fused GPU top-10 lists agree on 50/50 queries in each sample.
NDCG@10 is identical across CPU, fused GPU and literal FP64 reference: 0.98674
on tiny and 0.96547 on small. The maximum fused score errors are 4.00e-6 and
4.47e-6, respectively. GPU-encoded embeddings are shared by all scorer paths;
this study does not compare CPU-vs-GPU encoding.

Paired measurements use three warmups and six repetitions per backend, alternating
AB/BA, token limit 128, FP32 scoring / FP64 self terms, 128-query batches, a 4 GB
chunk budget, k=100 / 1000 and 128 fused threads. Encoding and metrics are excluded.
Tiny medians are 77.18 / 75.36 ms (PyTorch / fused), with overlapping distributions.
Small medians are 752.11 / 712.84 ms (1.055x); peak PyTorch-allocated memory is
1,511,663,104 / 1,460,983,808 bytes. These remain **provisional** under the repository's
rule requiring report50k equivalence before final speed claims.
Observed summaries and raw paired timing samples are recorded under
`results/fused/trained_t4_20261215/`.

## Remaining validation and limitations

The larger report50k check is still pending. Its 3,673,948 document tokens require
11,286,368,256 bytes in FP32, which is unsuitable for ordinary allocation on a
12.67 GB Colab host shared with the notebook and Python. Optional file-backed
storage preserves tokenisation, sorting, encoder batches and token values; only
storage changes. Literal FP64 reference evaluation now converts 64 documents at
a time, retaining the original formula and stable global ranking. All 43 targeted
GPU/storage/reference tests pass (25.66 seconds, five expected small-grid warnings),
including exact equality of ordinary/file-backed encoding and reference ordering
across a chunk boundary. Large-corpus CPU reference/scoring can take substantial
time. Full trained report50k quality and paired timing still need completion.
No approximation or lower precision is introduced. No retrieval-quality gain is claimed.

## Draft AI-use disclosure for this extension

AI assistance was used to develop the kernel and experiment scripts, debug dependency
compatibility, analyse outputs and draft explanatory text. The stated GPU tests and
measurements were executed, and unsuccessful setup attempts and limitations were
identified. The team should review this implementation and evidence before incorporating
it into the final report; the full project's AI-use appendix may need additional details.
