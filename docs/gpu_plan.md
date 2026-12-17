# GPU implementation of energy distance retrieval

What runs on the GPU and why. Background is in [`prior_work.md`](prior_work.md); every
measurement is in [`../results/SUMMARY.md`](../results/SUMMARY.md).

Ranking with energy distance has three steps: encode every passage and question with
DistilBERT (a passage becomes one vector, a question one vector per token), score every
question against every passage, and keep the best passages per question. Encoding and scoring
run on the GPU; only the metrics run on the CPU. On the report's test subset (7,405 questions,
50,000 passages) scoring means 8 billion distances between 768-dimensional vectors: 1.8 s on
one RTX 2080 Ti, against 15.5 s on a 12-core CPU and 14 to 18 s for the prior work's loop on
the same GPU. Encoding takes about 50 s either way, so energy distance adds about 3% to an
evaluation compared with cosine.

## 1. The computation

A query has `n_q` token vectors `x_1 … x_n` (including `[CLS]` and `[SEP]`); document `j` has
one vector `y_j`.

```
A[q,j] = (1/n_q)  Σ_i   ‖x_i - y_j‖₂          cross term
B[q]   = (1/n_q²) Σ_i,k ‖x_i - x_k‖₂          query self term
score[q,j] = -(2·A[q,j] - B[q])
```

| | 50,000-passage subset | Full corpus (5.23M passages) |
|---|---|---|
| Query tokens (mean 21.6, max 67 per query) | 159,875 | 159,875 |
| Token-document distances (cross term) | 8.0e9 | 8.4e11 |
| Token-token distances (self term) | 3.8e6 | 3.8e6 |
| Full distance table in float32 | 32 GB | 3.3 TB |

The cross term is the whole cost.

## 2. The scoring kernel

Code: `cross_term` and `self_term` in `src/edgpu/energy.py`, `retrieve` in `src/edgpu/retrieve.py`.

- One matrix multiplication for all distances. `‖x - y‖² = ‖x‖² + ‖y‖² - 2·x·y`, so for a
  slice of queries with `T` tokens and a chunk of `C` documents all dot products are one
  `[T, 768] x [768, C]` multiplication. The lengths are added, round-off below zero is clamped,
  and the square root is taken in place in the same buffer.
- The mean over tokens is a second, small matrix multiplication with weights `1/n_q` on
  real tokens and 0 on padding.
- Queries are sorted by length, so batches of 128 waste 3% of the work on padding instead
  of tripling it.
- The corpus is cut into chunks sized from a memory budget that leaves room for the
  distance table and the chunk's own vectors. With 4 GiB, 128 queries and 50,000 documents fit
  in one chunk at a 2.3 GiB peak.
- Top-k is merged on the GPU after each chunk, so only the final `[queries, k]` result is
  copied back.
- The self term is computed once per query in float64 with the diagonal set to exactly
  zero. In float32 the dot-product formula leaves up to 2e-4 of round-off in a squared
  self-distance, which becomes 1e-2 after the square root.

`B[q]` shifts every score of a query by the same amount, so it never changes a ranking, and
cross-entropy ignores it too; training uses only the cross term.

## 3. Precision

- Scoring is float32: the largest error against a literal float64 reference is about 1e-5,
  while the typical gap between the first and second document is 0.07.
- float16 scoring is not used: in a synthetic test it was 1.65x faster but changed the top-10
  of 19% of queries.
- Encoding is float32, so CPU and GPU vectors differ by at most 3e-5 per component. Training
  uses float16 autocast with the distances in float32.
- CPU and GPU can swap two passages whose exact scores are closer than float32 round-off.
  `scripts/check_equivalence.py` scores every such case in float64.

## 4. Documents as clouds (`ed-cloud`)

The document stays a cloud of token vectors `y_j1 … y_jm`, and the score is the energy
distance between the two clouds:

```
A[q,j] = (1/(n_q·m_j)) Σ_i,l ‖x_i - y_jl‖      cross term
C[j]   = (1/m_j²)      Σ_l,m ‖y_jl - y_jm‖     document self term
score[q,j] = -(2·A[q,j] - B[q] - C[j])
```

D² is never negative, and a one-token document has C = 0, which gives back section 1. Unlike
B, C differs per document, so it changes the ranking and stays in the score and the loss.

The kernel is the same multiplication with every document token as a column,
`[query tokens, 768] x [768, document tokens]`, averaged over each query's tokens and then
over each document's tokens (`cross_term_clouds`). Documents are sorted by length, a chunk is
a number of document tokens, and C is computed per chunk in float64.

| | Single-vector documents | Document clouds (73 tokens per passage) |
|---|---|---|
| Stored vectors, 50,000 passages | 50,000 (0.15 GB) | 3,673,948 (11 GB in float32) |
| Distances, 7,405 queries | 8.0e9 | 5.9e11 |
| Scoring on one 2080 Ti / TITAN V | 1.8 s / 1.7 s | 133 s / 130 s |
| Peak GPU memory while scoring | 2.3 GB | 2.4 GB |
| Stored vectors, full corpus | 16 GB | over 1 TB (estimate) |

The full corpus would need two stages: a single-vector pass that keeps the best candidates
per question, then cloud scoring of those candidates only. It is not built, so
`evaluate.py --sim ed-cloud` runs on the named samples.

Training (`train.py --sim ed-cloud`) uses `training_scores_clouds`, C - 2·A in float32 without
in-place operations. Squared distances are clamped at 1e-12 before the square root, and a
document token's distance to itself is set to zero afterwards, so gradients stay finite.

## 5. Fused distance kernel (`--cloud-backend numba`)

With document clouds the `[B·L, C·M]` dot-product table is read and written several times
after the multiplication: scale, add the lengths, clamp, square root, then two masked means.
`src/edgpu/fused.py` keeps the float32 multiplication and replaces everything after it with
one Numba CUDA kernel. Each block handles one (query, document) pair, reads its slice of the
table once, converts dot products to distances, and reduces them to the masked mean in shared
memory. The self terms, top-k and float32 accuracy are unchanged; results are in section 10 of
[`../results/SUMMARY.md`](../results/SUMMARY.md).
