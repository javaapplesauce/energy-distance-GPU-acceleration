# Plans for the next stage

Three plans, each with a plain-language part first and the technical part after:

1. [More datasets](#1-more-datasets), in progress.
2. [Faster encoding](#2-faster-encoding), planned, not started.
3. [Other distances inside energy distance](#3-other-distances-inside-energy-distance), on hold.
4. [Documents as clouds](#4-documents-as-clouds), code written, experiments not started.

Measurements so far are in [`../results/SUMMARY.md`](../results/SUMMARY.md). Numbers marked
"estimate" below are projections, not measurements.

## The rules every comparison follows

These came out of the HotpotQA work and apply to every new dataset and training run.

- **Same seed on both sides.** A seed fixes the order of the training batches, and that order
  moves ED and cosine together. ED is compared with the cosine model trained with the same
  seed, never across seeds.
- **At least two seeds per method** before saying one method is ahead. On HotpotQA two seeds
  of one configuration differed by up to 0.016 NDCG@10, more than any gap between the methods.
- **Same loss scale and token limit on both sides.** The prior work's question-length pattern
  came from comparing scale 100 with scale 20.
- **Same GPU model, or a control that shows it does not matter.** The first models were
  trained on different cards; the control runs are in `results/SUMMARY.md`.
- **A gap counts only if it has the same sign in every matched pair.**

## 1. More datasets

### In plain language

So far every number is on HotpotQA. Two different questions can be asked of another dataset:

- **Out of domain:** take the models already trained on HotpotQA and test them, unchanged, on
  a dataset they never saw. This needs no training, only encoding the new corpus, and it
  shows how well each method's model transfers.
- **In domain:** train new models on the other dataset's own training pairs and test them
  there. This is the same experiment as HotpotQA, repeated on different data.

Not every dataset allows both. ArguAna has no training pairs at all (it is a test set only),
so it can only be used out of domain. FEVER has 140,085 training pairs and a 5.4M-passage
corpus, so it supports both.

### Out of domain (done, results in `results/SUMMARY.md` section 6)

`scripts/evaluate.py --dataset <name>` scores a model on the whole test set of any BEIR
dataset. The loader was checked by reproducing a published number: the public model
`all-MiniLM-L6-v2` scores NDCG@10 0.50167 on ArguAna here, and 50.17 is the published value.

| Dataset | Test queries | Passages | Typical query | Training pairs |
|---|---|---|---|---|
| ArguAna | 1,406 | 8,674 | a whole argument, median 174 words | none |
| SciFact | 300 | 5,183 | a scientific claim | 919 |
| NFCorpus | 323 | 3,633 | a few words | 110,575 |
| FiQA | 648 | 57,638 | a financial question | 14,166 |
| SCIDOCS | 1,000 | 25,657 | a paper title | none |
| FEVER | 6,666 | 5.42M | a claim, median 8 words | 140,085 |

All nine models were evaluated on the five small sets, each ED model against the cosine model
with the same seed and token limit. FEVER out of domain needs a 5.4M-passage encode per
model (about 95 minutes), so it was run for the four 128-token models only.

### In domain on FEVER (planned)

FEVER is the natural second training set: it has about as many training pairs as HotpotQA
(140,085 against 170,000), a corpus of the same size, and stored results from the prior work
with ED behind (0.427 against 0.488 NDCG@10). Its
queries are short claims: 90% of test queries are under 13 words. On HotpotQA that is where
the cosine model trained at loss scale 20 gained 0.056 over the one trained at scale 100, so
the loss scale has to be part of the FEVER design from the start.

| Run | Method | Loss scale | Seeds | Purpose |
|---|---|---|---|---|
| 1–2 | ED | 100 | 42, 43 | the comparison itself |
| 3–4 | cosine | 100 | 42, 43 | |
| 5 | ED | 20 | 42 | does the scale explain the prior FEVER gap? |
| 6 | cosine | 20 | 42 | |

Same recipe as HotpotQA (DistilBERT, batch 16, 10 epochs, lr 2e-5, 128 tokens). The best
epoch is chosen on 20% of FEVER's dev queries with their relevant passages, as on HotpotQA.

Code changes: `load_train_pairs(dataset)` and a per-dataset dev sample in `src/edgpu/data.py`,
`--dataset` in `scripts/train.py`. Evaluation already works.

Cost (estimate): 87,560 steps is about 1 h 30 of training per model, plus about 95 minutes to
encode the corpus (measured in the out-of-domain runs), so a little over 3 hours per model
and about 19 GPU-hours for the six runs. With the faster encoding of section 2 it is a little
over 2 hours per model. That is the reason to do section 2 first.

## 2. Faster encoding

### In plain language

Evaluating one model on the full HotpotQA corpus takes about 80 minutes, and 77 of those
minutes are "encoding": running each of the 5.2 million passages through DistilBERT to get its
vector. Scoring with energy distance, the part this project accelerated, is the remaining 3
minutes. Encoding costs the same for cosine and for energy distance, so making it faster does
not change the comparison between them. It makes every experiment cheaper, and the FEVER plan
above needs six more full-corpus encodes.

Encoding has two parts. First the CPU cuts each passage into tokens (word pieces) and looks
up their ids. Then the GPU runs the model on batches of passages. Four changes, in order of
how much they give for how little risk:

1. **Let the GPU compute in half precision.** These cards multiply 16-bit numbers four to
   seven times faster than 32-bit ones. Training already does this. Measured on the
   50,000-passage test set: 46.6 s becomes 19.5 s. The vectors change in the fourth decimal
   place, so this step needs an accuracy check, described below.
2. **Use more than one GPU.** The corpus is already cut into 21 parts of 250,000 passages
   that are encoded and saved independently. Two cards can each take half of the parts.
3. **Tokenise once.** Every model in the project uses the same tokenizer, so the token ids of
   a corpus are identical for all of them. Today they are recomputed for every model.
4. **Store the vectors in half precision.** This does not speed up encoding, but it halves
   the 16 GB a full corpus takes on disk per model (the cache is at 145 GB).

| | Full HotpotQA corpus, one model |
|---|---|
| Today (measured) | 77 to 79 min |
| + half precision (estimate from the 50k measurement) | about 33 min |
| + two GPUs (estimate) | about 17 min |
| + tokenise once (estimate) | about 11 min |

### What was measured

50,000 passages, 128 tokens, ED model, RTX 2080 Ti, one pass each:

| | float32 | float16 autocast |
|---|---|---|
| Encode passages, batch 128 | 46.6 s | 19.5 s |
| Encode passages, batch 512 | 46.8 s | 17.5 s |
| Encode 7,405 queries | 3.5 s | 1.7 s |
| of which tokenising the passages (CPU) | 6.7 s | 6.7 s |
| NDCG@1 / @5 / @10 | 0.86455 / 0.78360 / 0.80460 | 0.86442 / 0.78348 / 0.80454 |

Tokenising is 14% of the time today and would be about a third once the model pass is in half
precision, which is why step 3 follows step 1.

Half precision is **not** equivalent in the sense used for CPU against GPU. Vector components
move by up to 5e-4, the top-10 list is identical for 7,111 of 7,405 queries, and the same ten
passages are returned for 7,353. The change in NDCG@10 is 0.00006, against 0.002 to 0.016
between two training seeds.

### Acceptance test

Half-precision encoding is accepted for a model if all of these hold:

1. NDCG@10 moves by less than 0.0005 on the 50,000-passage set and on the full corpus.
2. This holds for an ED model and for a cosine model.
3. ED minus cosine for a matched pair moves by less than 0.0005.

Float32 stays the default for the CPU-against-GPU equivalence checks. Results always state
which precision encoded them, and the two models of a comparison always use the same one.

### Implementation

| Step | Where | Change |
|---|---|---|
| 1 | `Encoder` in `src/edgpu/encode.py` | `fp16` option: run the model under `torch.autocast("cuda", dtype=torch.float16)`, convert the output to float32 as now. Cache names get an `fp16` tag so the two kinds of vectors never mix. Default batch 512 under fp16. |
| 1 | `scripts/evaluate.py`, `scripts/benchmark.py` | `--fp16` flag; benchmark reports tokenise / model / copy times separately. |
| 1 | `scripts/check_equivalence.py` | float32 against float16 comparison with the three criteria above, written to `results/equivalence/`. |
| 2 | `embed_full_corpus` | `devices` list. One worker process per GPU takes part numbers from a shared queue and writes the same `docs-XXXXXXXX.pt` files as today, so an interrupted run still resumes. |
| 3 | new `token_ids(dataset, tokenizer)` in `encode.py` | Tokenise a corpus once at 512 tokens, store ids as `uint16` with offsets under `cache/tokens/`. Truncate to the model's limit when batching. Batches are then grouped by token count instead of character count. |
| 4 | part files | Save as float16, load as float32. Covered by the same acceptance test. |

Machine constraints (from the audit of this workstation):

- Half precision means **float16**. bfloat16 is emulated on these cards and slower than
  float32. There is no TF32 and no FlashAttention-2.
- The three GPUs are a TITAN V and two RTX 2080 Ti with no direct link between them, which
  does not matter here because the workers share nothing. GPU 2 drives the display, so the
  default is GPUs 0 and 1.
- A part encoded on the TITAN V and one encoded on a 2080 Ti differ in the last float32 bits,
  like CPU and GPU do. The multi-GPU run is checked against a single-GPU run the same way:
  identical NDCG to five decimals, differing lists only at near-ties.
- `torch.compile` works on this driver. It is tried last and kept only if it is measurably
  faster.

The mid-point report also asks for a PyTorch Profiler trace. Profiling the encoder before and
after step 1 gives that trace and confirms where the time goes.

Effort: steps 1 and 2 are about a day including the checks; steps 3 and 4 another day.

## 3. Other distances inside energy distance

**On hold.** This is the implementation plan for when it is picked up.

### In plain language

Energy distance averages the distance from each question token to the document. "Distance"
has so far meant the ordinary straight-line distance (called L2). The stretch goal is to try
other definitions:

- **L1 ("city block"):** add up the absolute differences in each of the 768 coordinates.
- **Fractional:** raise each coordinate difference to a power below 1 before adding. Small
  differences in many coordinates then count for more than one large difference.

The difficulty is speed. The straight-line distance has an algebraic shortcut: the squared
distance equals (length of x)² + (length of y)² − 2 × (x · y), and the dot products for
millions of pairs are a single matrix multiplication, the operation GPUs do best. That
shortcut is why scoring takes 1.8 s. L1 and fractional distances have no such shortcut. Each
of the 8 billion token–document pairs needs its own pass over 768 coordinates, about 6 × 10¹²
subtractions for the 50,000-passage set.

There is one variant that costs nothing. The statistics literature defines energy distance
with an exponent α: use (straight-line distance)^α, valid for α between 0 and 2. Our
implementation is α = 1. Because it is still the straight-line distance underneath, the
shortcut still applies and the change is one line. At α = 2 the score depends only on the
average of the question's tokens, so α moves smoothly between "only the average matters"
(2) and "the nearest tokens matter most" (towards 0).

### Stages

| Stage | What | New GPU code | Effort |
|---|---|---|---|
| A | Exponent α on the L2 distance (0.5, 1, 1.5) | none: `sqrt` becomes `pow(α/2)` in `cross_term` | hours, plus training |
| B | L1 and coordinate-wise p = 0.5 with PyTorch's built-in `torch.cdist(x, y, p)` | none | 1 to 2 days, plus training |
| C | A dedicated kernel, only if stage B is too slow to evaluate | yes | 3 to 5 days |

Each stage is a go/no-go for the next. If stage A or B shows no accuracy difference from
α = 1 across two matched seeds, stage C is not worth building.

### Training

A model has to be trained with the distance it is scored with, so each variant means new
models: two seeds each, compared with the cosine models of the same seeds.

- In training the distance is only needed inside a batch (16 questions × 16 passages), which
  is small enough for `torch.cdist` or plain broadcasting. No custom kernel is needed to
  train. The change is in `logits()` in `scripts/train.py`.
- **The loss scale must be re-set for each distance.** An L1 distance between 768-number
  vectors is roughly 20 times larger than the L2 distance between the same vectors, so scale
  100 would act like scale 2,000. The scale is chosen so that the typical score gap between
  the right passage and the best wrong one matches the L2 model at the start of training, and
  the choice is reported. The HotpotQA results showed that the scale alone changes which
  question lengths a model is good at.

### Evaluation

- **50,000 passages:** brute force with `torch.cdist`, in the same query-batch × passage-chunk
  loop as now. Estimate: a few seconds for L1, tens of seconds for p = 0.5. To be measured
  first, on a slice of 128 queries × 50,000 passages.
- **Full corpus:** brute force is 105 times that. Use two stages instead: a cheap first pass
  keeps 1,000 candidates per question, and the exact distance is computed only for those
  (7,405 × 1,000 passages, under a second). The first pass has to be validated for each
  distance by checking on the 50,000-passage set that the exact top-10 is inside the
  candidates.
- **Correctness:** `reference_scores` gets a `dist` argument and stays the float64 answer key.
  `scripts/check_equivalence.py` runs unchanged: same NDCG to five decimals on CPU and GPU,
  differing lists only at near-ties.

### Stage C: the dedicated kernel

Only if needed. Design:

- A drop-in for the matrix multiplication and square root in `cross_term`: token vectors
  `[T, 768]` and passage vectors `[C, 768]` in, the `[T, C]` distance table out. The masked
  mean, chunking and top-k stay as they are.
- One thread block handles a 16 × 16 tile of (token, passage) pairs and walks the 768
  coordinates in strips of 128 held in shared memory (8 KiB for the 16 tokens and 8 KiB for
  the 16 passages, inside the 64 KiB limit of the 2080 Ti). Each thread accumulates its pair's
  sum in a register.
- p = 1 is `abs`, p = 0.5 is `sqrt(abs)`; a general p needs `pow` per coordinate and is about
  ten times slower, so the first two are special-cased.
- Second step, if the table is the bottleneck: fuse the masked mean into the kernel so the
  `[T, C]` table is never written.

Toolchain, given this machine:

- The driver (535) supports CUDA 12.2 and PyTorch ships CUDA 12.8, so the kernel must be
  compiled ahead of time to machine code for the two architectures (`sm_70` for the TITAN V,
  `sm_75` for the 2080 Ti). Handing the driver intermediate code (PTX) from a newer toolchain
  fails with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`.
- First choice: `numba-cuda`, which is verified to work on this driver and needs no compiler
  install. It would be a new dependency of the project environment.
- Fallback: install `nvcc` from pip or conda (none is on the system) and build a small
  extension with `TORCH_CUDA_ARCH_LIST="7.0;7.5"` and no `+PTX`.
- A watchdog kills any single GPU call that runs for more than a few seconds, because the
  desktop holds a context on every card. Chunks are sized so that one call stays under one
  second, and the work runs on GPUs 0 and 1, not on the display card.

### Open questions for the mentors

- Which "fractional norm" is meant: the coordinate-wise one (Σ|xₖ − yₖ|ᵖ, p < 1) or the
  exponent α on the ordinary distance? The second is free; the first is stage B and C.
- For p < 1 the coordinate-wise form with the outer 1/p root is not a true distance (the
  triangle inequality fails). Without the root it is. Which one keeps the statistical meaning
  of energy distance should be settled before training models on it.

## 4. Documents as clouds

### In plain language

Until now only the question is a cloud of token vectors; each document is one averaged
vector. `--sim ed-cloud` keeps the document as a cloud too and scores with the energy
distance between the two clouds. The formulas, the kernel and the cost are in
[`gpu_plan.md`](gpu_plan.md), section 7. The code and its unit tests are in place. Nothing
has been trained or measured with it.

### First experiments

A model has to be trained with the score it is evaluated with, so this needs new models.

| Run | Method | Loss scale | Seeds | Compared with |
|---|---|---|---|---|
| 1–2 | ED, document clouds | 100 | 42, 43 | `ed-lr2e-05-s100`, `cos-lr2e-05-s100` and their seed-43 twins |

Same recipe as the existing models (128 tokens, lr 2e-5, 10 epochs), evaluated on the
50,000-passage subset. Before the numbers count:

1. `check_equivalence.py --sims ed-cloud` passes on `tiny`, `small` and `report50k`.
2. `benchmark.py --methods ed ed-cloud` gives the measured scoring time and memory, replacing
   the estimates in `gpu_plan.md`.

Things to watch:

- **The loss scale is not the same quantity.** The score now subtracts the document self
  term, so score gaps between passages are on a different scale than with pooled documents.
  Compare the size of the logits at the start of training with the `ed` model's before
  reading anything into a difference at scale 100, as for the other distances in section 3.
- **Existing models can be scored with `ed-cloud` without retraining,** but they were trained
  with pooled documents. That is a control, not the comparison.
- **Training cost** should be close to the `ed` models: the extra work is a 2,048 × 2,048
  distance table per batch.

### Full corpus

Document clouds for 5.23M passages are over 1 TB, so the full corpus needs two stages:

1. First pass with pooled documents (`ed` or `cos` scoring, as today) keeps the top 100 to
   1,000 passages per question.
2. The candidates are encoded as clouds in parts and re-scored pair by pair. This needs a
   pairwise form of the kernel (one question against its own candidates) and streaming,
   because even the candidates' clouds do not fit in memory at once.

The first pass has to be validated on the 50,000-passage subset, where the exact answer is
available: the exact `ed-cloud` top-10 must be inside the candidates. Not built yet.
