# GPU implementation of energy distance retrieval

What is computed on the GPU and why. Background on the method and the prior work is in
[`prior_work.md`](prior_work.md); every measurement is in
[`../results/SUMMARY.md`](../results/SUMMARY.md).

## In plain language

Ranking documents with energy distance takes three steps:

1. **Encode.** Run every document and every question through DistilBERT. A document becomes
   one vector; a question becomes one vector per token.
2. **Score.** For every question and every document, average the distance from each of the
   question's token vectors to the document vector.
3. **Rank.** Keep the best-scoring documents for each question and compute NDCG.

Steps 1 and 2 are large amounts of identical, independent arithmetic, which is what a GPU is
built for, so both go on the GPU. Step 3 is tiny and stays on the CPU, apart from picking
the top documents, which happens on the GPU so the full score table never has to leave it.

The scoring step is the part that is specific to energy distance. For the report's test set
(7,405 questions, 50,000 passages) it means 8 billion distances between 768-number vectors.
Our implementation does that in 1.8 seconds on one RTX 2080 Ti, against 15.5 seconds on a
12-core CPU and 14 to 18 seconds for the prior work's scoring loop on the same GPU. Encoding
the text takes about 50 seconds whichever similarity is used, so energy distance adds about
3% to the total evaluation time compared with cosine.

## 1. The computation

A query `q` has `n_q` token vectors `x_1 … x_n` (including `[CLS]` and `[SEP]`); document `j`
has one vector `y_j`. All vectors have 768 dimensions.

```
A[q,j] = (1/n_q)  Σ_i   ‖x_i − y_j‖₂          cross term
B[q]   = (1/n_q²) Σ_i,k ‖x_i − x_k‖₂          query self term
D²[q,j] = 2·A[q,j] − B[q]                     (document self term = 0: one point)
score[q,j] = −D²[q,j]
```

Sizes on HotpotQA test:

| | 50,000-passage subset | Full corpus (5.23M passages) |
|---|---|---|
| Queries | 7,405 | 7,405 |
| Query tokens (mean 21.6, max 67 per query) | 159,875 | 159,875 |
| Token–document distances (cross term) | 8.0 × 10⁹ | 8.4 × 10¹¹ |
| Token–token distances (self term) | 3.8 × 10⁶ | 3.8 × 10⁶ |
| Full distance table in float32 | 32 GB | 3.3 TB |

The cross term is the whole cost. The self term is two thousand times smaller.

## 2. What runs where

| Stage | Where | Why |
|---|---|---|
| Reading data, tokenising text | CPU | String processing |
| Encoding documents (DistilBERT, mean pooling) | GPU, result cached on disk | Largest cost overall; identical for cosine and energy distance |
| Encoding queries (DistilBERT, all token vectors) | GPU, result cached | Same model pass, keeping the per-token output |
| Squared lengths `‖x‖²`, `‖y‖²` | GPU, once | Reused by every distance |
| Query self term `B[q]` | GPU, once per query, float64 | Tiny; float64 keeps it exact |
| **Cross term `A[q,j]`** | **GPU, in slices** | The 8 billion distances |
| Top-k documents per query | GPU | Avoids copying a 7,405 × 50,000 score table to the CPU |
| NDCG, recall | CPU, `pytrec_eval` | Small, and the same metric code BEIR and MTEB use |

## 3. How the scoring kernel works

Code: `cross_term` and `query_self_term` in `src/edgpu/energy.py`, `retrieve` in
`src/edgpu/retrieve.py`.

**One matrix multiplication for all distances.** The squared distance between two vectors is
`‖x‖² + ‖y‖² − 2·x·y`. For a slice of queries with `T` tokens in total and a chunk of `C`
documents, all the dot products `x·y` are a single `[T, 768] × [768, C]` matrix
multiplication, the operation GPUs are most heavily optimised for. The lengths are added,
negatives from round-off are clamped to zero, and the square root is taken, all in place in
the same `[T, C]` buffer.

**The average over tokens is a second, small matrix multiplication.** Each query has a weight
vector that is `1/n_q` on its real tokens and `0` on padding. Multiplying it into the
distance table gives the masked mean without creating another large tensor.

**Queries are sorted by length.** Queries in a batch must be padded to the same length, and
distances to padding are wasted work. Batching 128 queries of similar length wastes 3% of
the work. Padding every query to the longest one (67 tokens) would triple it.

**The corpus is processed in chunks sized from a memory budget.** The chunk must leave room
for the distance table of one query batch and for the chunk's own vectors. With a 4 GiB
budget, 128 queries and 50,000 documents fit in one chunk and the peak is 2.3 GiB. A larger
corpus is cut into several chunks automatically.

**Top-k is merged on the GPU.** After each chunk, the best `k` documents of that chunk are
merged with the best `k` so far using `torch.topk`. Only the final `[queries, k]` result is
copied to the CPU.

**The self term is computed once per query,** in float64, with the diagonal (the distance of
a token to itself) set to exactly zero. Going through the dot-product formula in float32
leaves up to 2e-4 of round-off in a squared self-distance, which the square root turns into
as much as 1e-2.

## 4. The self term does not change the ranking

`B[q]` depends only on the query. For a fixed query it shifts every document's score by the
same amount, so the order of documents is unchanged. The same is true of the training loss:
cross-entropy over a row of scores ignores a constant added to the whole row.

So with one vector per document, **ranking by energy distance is ranking by the average
token-to-document distance**. A unit test confirms this
(`test_self_term_shifts_scores_but_not_rankings`), and the training loss uses only the cross
term.

- The intra-query distances do not need accelerating for ranking; they can be skipped. They
  are still computed so that scores are true −D² values.
- The self term starts to matter if scores are compared across queries (for example with a
  threshold), or if documents also become clouds of vectors. In that case the document self
  term differs per document and does change the ranking.

## 5. Precision

- **Scoring uses float32.** Against a float64 reference that follows the formula literally,
  the largest error in any score is about 1e-5. Scores are roughly between −3.5 and −8, and
  the typical gap between the best and second-best document is 0.07.
- **Half precision (float16) is not used for scoring.** In a synthetic test it made the
  kernel 1.65× faster but changed the top-10 for 19% of queries. It has not been tried on
  real embeddings.
- **Encoding uses float32,** so that CPU and GPU vectors match as closely as possible (they
  differ by at most 3e-5 per component). Training uses float16 mixed precision with the
  distance computation forced to float32.
- **CPU and GPU can order near-ties differently.** Two passages whose exact scores are closer
  than float32 round-off may swap. `scripts/check_equivalence.py` checks every such case in
  float64; re-scoring the top-k in float64 would remove them.

## 6. What could still be made faster

Encoding is 96% of the time, so that is where further speed has to come from: float16
autocast and both GPUs in parallel, each gated on the equivalence check. On the scoring side
the remaining ideas are a fused square-root-and-average kernel (in a synthetic test the
matrix multiplication was about half of the kernel time), multi-GPU scoring over corpus
chunks, and a tuned cosine baseline. Other norms (L1, fractional exponents) cannot use the
dot-product trick and would need their own kernel.

## 7. Documents as clouds (`ed-cloud`)

Implemented, checked against the float64 reference on `tiny`, `small` and `report50k`
(the CPU-against-GPU table is in section 4 of `results/SUMMARY.md`), and trained with two
seeds (`results/SUMMARY.md` section 9). The table below gives the measured sizes and times;
the full-corpus row is still an estimate.

**In plain language.** So far a document is squeezed into one vector, the average of its
token vectors, and only the question is a cloud. Here the document stays a cloud as well, and
the score is the energy distance between the two clouds. A document is then described by
where its tokens are *and* how spread out they are.

```
A[q,j] = (1/(n_q·m_j)) Σ_i,l ‖x_i − y_jl‖      cross term: every query token to every document token
B[q]   = (1/n_q²)      Σ_i,k ‖x_i − x_k‖       query self term
C[j]   = (1/m_j²)      Σ_l,m ‖y_jl − y_jm‖     document self term
D²[q,j] = 2·A[q,j] − B[q] − C[j]
```

With this definition D² is never negative and is zero only when the two clouds are the same
distribution. A document with one token has C = 0, which gives back the formula of section 1.

**The document self term matters.** B is the same for every document of a query and still
drops out of the ranking and the loss. C is different for every document: a document whose
tokens are spread widely gets a bonus of C. It cannot be skipped, at retrieval or in training.

**The kernel is the same matrix multiplication with more columns.** Every document token is a
column, so a slice is `[query tokens, 768] × [768, document tokens]`. The table is averaged
over each query's tokens as before and then over each document's tokens (`cross_term_clouds`).
Documents are sorted by length like queries, and a chunk is a number of document tokens taken
from the same memory budget. C is computed once per chunk in float64, in small slices.

**Cost.** Both the stored vectors and the number of distances grow by the average number of
tokens per document.

| | Single-vector documents | Document clouds (measured, 73 tokens per passage) |
|---|---|---|
| Stored vectors, 50,000 passages | 50,000 (0.15 GB) | 3,673,948 (11 GB in float32) |
| Distances, 7,405 queries | 8.0 × 10⁹ | 5.9 × 10¹¹ |
| Scoring on one 2080 Ti / TITAN V | 1.8 s / 1.7 s | 133 s / 130 s |
| Peak GPU memory while scoring | 2.3 GB | 2.4 GB |
| Stored vectors, full corpus | 16 GB | over 1 TB (estimate) |

Measured by `benchmark.py --methods ed ed-cloud --subsets report50k` with the seed-42
document-cloud model (`results/benchmark/edcloud-lr2e-05-s100.json`).

So the 50,000-passage subset can be scored exactly, and the full corpus cannot be held at all.
`evaluate.py --sim ed-cloud` therefore accepts the named samples only. The full corpus needs
two stages: a single-vector first pass keeps the best candidates per question, and only those
passages are encoded as clouds and re-scored (`next_steps.md`, section 5).

**Training.** `train.py --sim ed-cloud` uses `training_scores_clouds`: C − 2·A in float32,
without in-place operations. A square root has an infinite slope at zero, so squared distances
are clamped at 1e-12 and the distance of a document token to itself is set to exactly zero
after the square root, which also blocks the gradient through it.
