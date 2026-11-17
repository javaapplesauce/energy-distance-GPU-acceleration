# GPU implementation plan for energy distance retrieval

What we compute on the GPU, why, and what we measured after building it. Background on the
method and on the prior work is in [`prior_work.md`](prior_work.md); result tables are in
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
Our GPU implementation does that in **1.8 seconds** on one RTX 2080 Ti. The same step takes
15.5 seconds on this machine's 12-core CPU and 17.7 seconds with the prior work's scoring
loop on the same GPU. Encoding the text takes about 50 seconds whichever similarity is used,
so energy distance now adds about 3% to the total evaluation time compared with cosine.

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
| Token–token distances (self term) | about 4 × 10⁶ | about 4 × 10⁶ |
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

Code: `src/edgpu/energy.py` (`cross_term`, `query_self_term`) and `src/edgpu/retrieve.py`.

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

**The corpus is processed in chunks sized from a memory budget.** The distance table for one
batch against all documents must fit in GPU memory. With a 4 GiB budget, 128 queries and
50,000 documents fit in one chunk and the peak is 2.3 GiB. A larger corpus is cut into
several chunks automatically.

**Top-k is merged on the GPU.** After each chunk, the best `k` documents of that chunk are
merged with the best `k` so far using `torch.topk`. Only the final `[queries, k]` result is
copied to the CPU.

**The self term is computed once per query,** in float64, with the diagonal (the distance of
a token to itself) set to exactly zero. Going through the dot-product formula in float32
leaves up to 2e-4 of round-off in a squared self-distance (measured on the trained model),
which the square root turns into as much as 1e-2.

## 4. The self term does not change the ranking

`B[q]` depends only on the query. For a fixed query it shifts every document's score by the
same amount, so the order of documents is unchanged. The same is true of the training loss:
cross-entropy over a row of scores ignores a constant added to the whole row.

So with one vector per document, **ranking by energy distance is ranking by the average
token-to-document distance**. A unit test confirms this on random data
(`test_self_term_shifts_scores_but_not_rankings`), and our training loss uses only the cross
term.

Consequences:

- The intra-query distances were raised in the meeting as the hard part to accelerate. For
  ranking with single-vector documents they do not need accelerating; they can be skipped.
  We still compute them so scores are true −D² values.
- The self term starts to matter if scores are compared across queries (for example with a
  threshold), or if documents also become clouds of vectors. In that case the document self
  term differs per document and does change the ranking.

## 5. Precision

- **Scoring uses float32.** Against a float64 reference that follows the formula literally,
  the largest error in any score is about 1e-5. Scores are roughly between −3.5 and −8, and
  the typical gap between the best and second-best document is 0.07.
- **Half precision (float16) is not used for scoring.** In a synthetic test it made the
  matrix multiplication faster (1.65× for the kernel) but changed the top-10 for 19% of
  queries. It has not been tried on real embeddings.
- **Encoding uses float32** so that CPU and GPU vectors match as closely as possible (they
  differ by at most 3e-5 per component). Training uses float16 mixed precision with the
  distance computation forced to float32.

## 6. Checking that the GPU gives the same answer

Script: `scripts/check_equivalence.py`. Each subset is scored four ways: a float64 reference
on the CPU that loops over (query, document) pairs, the fast kernel on the CPU, the same
kernel on the GPU with the same vectors, and the GPU for both encoding and scoring.

| Subset | Model | NDCG@1/5/10 across paths | Top-10 lists, CPU vs GPU |
|---|---|---|---|
| `tiny` (50 × 100) | base, ED-trained, cosine-trained | identical to 5 decimals | identical for 50/50 queries |
| `small` (50 × 1,000) | base, ED-trained, cosine-trained | identical to 5 decimals | identical for 50/50 queries, except one near-tie when the ED-trained model is scored with cosine |
| `report50k` (7,405 × 50,000) | ED-trained | identical to 5 decimals | identical for 7,389/7,405; 16 near-ties |
| `report50k` | cosine-trained | identical to 5 decimals | identical for 7,403/7,405 (cosine) |
| `report50k` | base (untrained) | differ by at most 0.00003 | identical for 7,399/7,405 (cosine), 7,402/7,405 (ED) |

A **near-tie** is a pair of documents whose exact scores are closer together than float32
round-off, so the CPU and the GPU, which add numbers in a different order, can place them
either way round. For every list that differed we computed the exact float64 scores of the
documents involved. The largest gap between two swapped documents was 5.2e-6 for energy
distance, where the two paths' round-off allows 3.6e-5, and 1.2e-6 for cosine, where it
allows 2.4e-6. There were no differences that round-off does not explain.

The kernel is also unit-tested against the prior work's `energy_distance` function, copied
unchanged into `tests/prior_impl.py`: the two agree to 1e-4 on every score.

## 7. Measured runtime

Machine: i9-10920X (12 cores), RTX 2080 Ti 11 GB, TITAN V 12 GB, torch 2.10.0, driver
535.230.02. Median of 5 runs after one warm-up, with the GPU synchronised before each clock
reading. Subset: 7,405 queries × 50,000 passages, ED-trained model.

| Stage | CPU (12 threads) | RTX 2080 Ti | TITAN V |
|---|---|---|---|
| Encode queries | 30.1 s | 3.4 s | 3.4 s |
| Encode documents | 415.8 s | 46.1 s | 43.9 s |
| Batch queries + self term | 0.21 s | 0.18 s | 0.17 s |
| **Cross term + top-k (ours)** | **15.5 s** | **1.77 s** | **1.68 s** |
| Cross term + top-k (prior scoring loop) | not run | 17.7 s | 17.5 s |
| Peak GPU memory, ours / prior | | 2.3 / 9.2 GiB | 2.3 / 9.2 GiB |
| Cosine scoring + top-k, for comparison | 1.87 s | 0.17 s | 0.17 s |
| Metrics (`pytrec_eval`) | 3.8 s | 3.7 s | 3.9 s |

Reading the table:

- **GPU vs CPU, same code:** scoring is 8.8× faster on the 2080 Ti and 9.2× on the TITAN V.
  Encoding is 9× faster.
- **Ours vs the prior scoring loop, same GPU:** 10× faster with a quarter of the memory.
  The prior loop is the function from the prior evaluator driven the way that evaluator
  drives it (unsorted batches of 128, top-1,001 through a Python heap). Both produce the
  same NDCG@10 (0.80460).
- **Energy distance vs cosine:** scoring is 10× more expensive, but that is 1.6 seconds
  against about 50 seconds of encoding, so the whole evaluation is about 3% slower.
- **Where the time goes on the GPU:** of the time spent encoding and scoring, encoding is
  96%. Computing the metrics on the CPU now takes longer than scoring.

The report gives 41,588 s for energy distance and 71 s for cosine on this subset. Those were
measured on a V100 with a different pipeline, so they are not a like-for-like baseline; the
17.7 s row above is.

## 8. Next steps

Measured results suggest this order:

1. **Full corpus (5.23M passages): done on 2026-11-16.** Scoring took 185 s on one TITAN V
   and encoding 77 minutes (1,127 passages per second), so energy distance costs about 4%
   more than cosine at this scale too. With two training seeds per method, energy distance
   is 0.002 to 0.003 NDCG@10 ahead of cosine, about the size of the variation between seeds,
   and the prior work's long-query pattern did not reproduce; see `results/SUMMARY.md`,
   section 4.
2. **Faster encoding,** since it is 96% of the time: float16 autocast and both idle GPUs in
   parallel. Each must pass the same equivalence check before it is used.
3. **Multi-GPU scoring** by giving each GPU its own share of corpus chunks. Only worth doing
   at full-corpus scale.
4. **Exact re-scoring of the top-k in float64,** which would remove the near-tie differences
   between CPU and GPU at negligible cost.
5. **A fused square-root-and-average kernel.** In a synthetic test the matrix multiplication
   was about half of the scoring time and the element-wise work most of the rest.
6. **Research directions from the meeting:** other norms (L1, fractional exponents), which
   cannot use the dot-product trick and would need their own kernel; the singular-value
   predictor for when to prefer energy distance over cosine; multi-vector documents.
