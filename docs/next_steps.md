# Plans for the next stage

Five plans, each with a plain-language part first and the technical part after:

1. [More datasets](#1-more-datasets), in progress.
2. [Faster encoding](#2-faster-encoding), planned, not started.
3. [Other distances inside energy distance](#3-other-distances-inside-energy-distance), on hold.
4. [Which vector components separate ED winners from cosine winners](#4-which-vector-components-separate-ed-winners-from-cosine-winners),
   done on 2026-12-03 except the tuned models; results in `results/SUMMARY.md` section 8.
5. [Documents as clouds](#5-documents-as-clouds), code merged, first models training (2026-12-06).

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

## 4. Which vector components separate ED winners from cosine winners

**Done on 2026-12-03, stages 0 to 6, except the tuned models of stage 6** (they do not exist
yet). Results are in [`../results/SUMMARY.md`](../results/SUMMARY.md) section 8 and
`results/components/`; what was done and what changed from the plan is in
[What was done](#what-was-done) at the end of this section. This is the second suggestion in
Prof. Kender's email of 2026-11-24, discussed in the meeting of 2026-11-30. His first
suggestion, a classifier on each query's singular values, needs the same labels, so stage 0
below serves both.

### In plain language

DistilBERT turns a question into a table of numbers: one row per token, 768 columns. A
**component** is one of the 768 columns. The suggestion has three steps.

1. **Z-transform.** For each column, subtract its average over every token of every question
   and divide by its standard deviation. Every column then has mean 0 and standard deviation
   1, so "+3 in column 421" and "+3 in column 5" mean the same thing: three standard
   deviations above typical. The raw columns cannot be compared this way. In our ED models
   column 308 sits 13 to 15 standard deviations away from zero.
2. **Feature selection.** A question is an **ED winner** if the ED model scores a higher
   NDCG@10 on it than the cosine model trained with the same seed, and a **cosine winner** if
   it is the other way round. Find the columns whose values differ between the two groups.
3. **Interpretation.** For each column that survives, say in words what makes it large: a
   kind of word, a place in the question, a kind of question.

The purpose is understanding, not accuracy or speed.

The difficulty is that which model wins on one question is mostly the luck of the training
run. The plan is built so that luck cannot pass for a finding. Labels are pooled over seeds.
Every analysis is repeated on a comparison in which no real difference can exist (two models
of the same method). Whatever is found on the test questions is checked once on questions
that were never looked at.

### What a first look showed

A scratch check on 2026-12-02, on files that already exist: the saved per-query NDCG@10 on
the full corpus, and the cached query token vectors of the 128-token models and of untrained
DistilBERT. Its three scripts are in `runs/scratch/component-pilot/`, which is not in the
repository. Stages 0 to 2 redo all of it properly.

| Question | What the check showed |
|---|---|
| How many winners are there? | In each matched pair at loss scale 100: 29 to 30% ED winners, 28 to 30% cosine winners, 41 to 43% ties (7,405 test questions) |
| How much of that is luck? | Most of it. Two cosine models that differ only in seed give 27% / 27% / 46%: nearly as many "winners" with no difference in method |
| Is any of it repeatable? | Yes. Among questions tied in neither of two matched pairs, the same method wins in both for 57 to 61%. For two same-method comparisons it is 49 to 53%. ED wins in all four scale-100 pairs on 340 questions and cosine on 325; 55 and 51 would be expected if the pairs were unrelated |
| Does question length explain it? | Not at scale 100: length alone, in words or in tokens, separates the winners with AUC 0.48 to 0.51 (0.5 is a coin flip). At scale 20 it is 0.60 to 0.61 |
| Are the raw columns comparable? | No. ED models: largest column offset 13 to 15 standard deviations, average token vector 65% as long as a typical token vector. Cosine models: 1.5 standard deviations and 23%. Untrained DistilBERT: 3.2 and 58% |
| Does column j mean the same thing in two models? | Yes. Over the same 159,875 tokens, column j of one model correlates with column j of another at a median of 0.81 to 0.82 (two seeds of one method), 0.66 (ED against cosine) and 0.57 to 0.61 (trained against untrained). For at least 99.5% of columns the best-matching column of the other model has the same index |
| Is there signal in the columns? | A faint one, spread over many columns. With labels pooled over the four pairs, 138 of 768 column means differ at a 5% false discovery rate, against 0 to 4 for same-method labels. The largest difference is 0.18 standard deviations. A ridge classifier on all columns (three fixed regularisation strengths, not tuned) has a cross-validated AUC of 0.55 to 0.58 on all winners, 0.61 to 0.65 on the 1,346 consistent winners, 0.53 to 0.57 when trained with one half of the models and tested on other questions with the other half, and 0.49 to 0.51 on same-method labels |
| Is one seed pair enough? | No. 33 column means pass in the seed-42 pair and none in the seed-43 pair, although the two sets of 768 differences correlate at 0.45 |
| Does the loss scale matter? | Yes. The pattern of differences at scale 20 correlates at −0.49 with the pattern at scale 100: columns that go with ED winners at one scale tend to go with cosine winners at the other |

What follows from it:

- **One pair's winner label is too noisy to analyse alone.** If a question's repeatable
  preference were known exactly, it would still agree with one pair's label only about 74% of
  the time (from the 61% agreement between pairs). Classifier accuracy is reported beside this
  ceiling, and labels are pooled over pairs.
- **Expect a direction more than a handful of columns.** Many small differences that repeat
  as a pattern, none large on its own. The interpretation step therefore describes the
  direction as a whole as well as its strongest single columns.
- **Every result belongs to one loss scale.** The temperature sweep, which the mentors want
  first, decides which two models are the fair pair. The analysis is a script that takes a
  list of matched pairs, so it is rerun on the tuned models when they exist.
- **Columns can be compared across models by index.** Without this, a column found in one
  seed could not be checked in another.

### Stages

| Stage | Question it answers | GPU time (estimate) | Effort (estimate) |
|---|---|---|---|
| 0. Labels | Who is a winner, and how repeatable is that? | none | 2 to 3 hours |
| 1. Z-transform and features | What is each question's value in each column? | none | 3 to 4 hours |
| 2. Selection with controls | Which columns separate the winners? | none | 1 day |
| 3. Confirmation | Does it hold on 4,358 questions never looked at? | about 1 hour | half a day |
| 4. Interpretation | What is each column sensitive to, in words? | minutes | 1 to 2 days |
| 5. Causes | Do the models rely on these columns, and which part of ED is responsible? | 3 to 4 hours | 1 to 2 days |
| 6. Other settings | Does it hold at scale 20, for the tuned models, on FEVER? | about 1 hour | half a day each |

No model is trained in any stage. Stages 0 to 2 use only files that already exist, so they
do not compete with the temperature sweep for the GPUs. Each stage is a go/no-go for the
next. If single columns do not survive stage 3 but the classifier does, stages 4 and 5 are
applied to its direction. If neither survives, that is the result and the work stops there.

### Stage 0: labels

- For each question and each matched pair (same seed, token limit and loss scale):
  Δ = NDCG@10 of the ED model − NDCG@10 of the cosine model, on the full corpus.
- **Per-pair label:** 1 if Δ > 0 (ED wins), 0 if Δ < 0 (cosine wins), as in the email. Ties
  are left out.
- **Pooled label:** the sign of the mean Δ over all pairs at one loss scale (3,007 ED and
  2,924 cosine at scale 100). **Consistent winners:** a method wins in at least 3 of the 4
  pairs and never loses (680 and 666).
- **A finer outcome that breaks ties:** the exact rank of each relevant passage in the full
  corpus under each model, compared as the mean difference of log2 rank. It needs one extra
  scoring pass per model on the cached passage vectors.
- **Null labels,** built the same way from same-method comparisons: seed 42 against seed 43
  for cosine and for ED, and the 2080 Ti against the TITAN V cosine model.
- **Repeatability:** agreement and kappa between pairs, split-half reliability of the pooled
  label, and the noise ceiling.

### Stage 1: z-transform and features

- Stack the token matrices of all analysed questions (159,875 × 768 for the test questions)
  and standardise each column. `[CLS]` and `[SEP]` count as tokens, as they do in scoring.
  Variants, to see whether a choice matters: without the two special tokens, every question
  weighted equally, statistics taken from the 85,000 training questions.
- Five summaries of each column over a question's tokens:

  | Summary | Why |
  |---|---|
  | Mean | The mean of the tokens is all that cosine sees |
  | Standard deviation | The first thing ED sees beyond the mean. To second order, the average token-to-passage distance is the distance from the centre of the tokens plus a term in their spread |
  | Maximum, minimum, share of tokens beyond ±2 | The "normalise, then look for outliers" reading from the meeting |

- Three encoders supply the token vectors: untrained DistilBERT (one fixed coordinate system
  for every pair), each pair's ED model, and each pair's cosine model. A finding should not
  depend on which one is used.
- Kept beside the features, as things a column might merely stand in for: number of tokens,
  number of words, and tokens per word (rare words and names are split into several tokens).

### Stage 2: selection with controls

Three families of methods, because they fail in different ways.

| Family | Methods | Catches |
|---|---|---|
| One column at a time | Standardised mean difference with Welch's test, Mann–Whitney AUC, mutual information. Benjamini–Hochberg at 5%, and a threshold from 1,000 label shuffles | Columns that differ on their own |
| All columns together, sparse | L1 and elastic-net logistic regression with stability selection: the share of 500 random half-samples in which a column is chosen | Columns that matter once others are accounted for; drops duplicates |
| Non-linear | Gradient-boosted trees with permutation importance on held-out folds | Threshold and outlier effects |

A column is reported as separating winners only if all of these hold:

1. at least two families select it on the pooled label;
2. its difference has the same sign in every matched pair (the rule at the top of this file),
   with the per-pair values shown;
3. no method selects it for a null label;
4. it is still selected after the number of tokens is regressed out.

How predictable the winner is, as a separate number: nested cross-validation with the
selection inside the folds, AUC with its interval, as a function of how many columns are kept
(1, 2, 5, 10, 20, 50, all). The shape of that curve says whether a few columns or a direction
carry the signal. It is shown beside the null labels, token count alone, the singular-value
features of the first suggestion, and the noise ceiling.

Two positive controls show the pipeline can find something that is there: an effect of known
size planted in one random column must be recovered, and the scale-20 pairs, where length is
known to matter, must bring up columns that track length.

### Stage 3: confirmation

Of the 5,447 dev questions, 1,089 chose the training epoch. The other 4,358 have been used
for nothing. They are scored against the full corpus with every model (the passage vectors
are cached; an estimated 5 minutes per model). The stage-2 list of columns and its classifier
are frozen first and evaluated on these questions once. The drop from stage 2 to stage 3 is
reported.

### Stage 4: interpretation

For each surviving column, and for the classifier's direction as a whole:

- **Tokens that set it off.** The tokens with the highest and lowest z-values, shown in their
  questions, over all 97,852 HotpotQA questions (about 2 million tokens; an estimated 45 s of
  encoding per model). And the average z of each word piece that occurs at least 20 times.
- **Probes.** How well the column detects each property of a token: part of speech,
  named-entity type, capitalised in the original text, function word, punctuation, number,
  question word, position in the question, continuation of a split word, special token,
  rarity. Tags come from spaCy and are matched to word pieces by character position. The
  output is a table of columns against properties. The named-entity rows test the mentors'
  hypothesis that names are where ED helps.
- **Question-level properties** for the per-question summaries: length, number of entities,
  bridge or comparison question (from the original HotpotQA release, joined by question ID),
  question word.
- **A description is one sentence with its evidence, and it is tested.** It is written as a
  rule ("the token is part of a person's name") and scored on held-out questions for how well
  the rule predicts the column. A description that fails is reported as "no clear meaning".
- **If single columns have no clear meaning,** which is common for raw transformer
  dimensions, the tokens are rotated to other axes (ICA, PCA on the z-scored tokens) and
  stages 2 to 4 are repeated on those. PCA over all questions is the dataset-level
  counterpart of the per-query SVD in the first suggestion.

### Stage 5: causes

Stages 2 to 4 show association: a column is larger for one group of questions. Three checks
ask whether the models use it.

- **Ablation.** Set one column to its average in the query tokens and in the passages, and
  score again. On the 50,000-passage set all 768 columns take an estimated 25 minutes per ED
  model and 3 minutes per cosine model (768 passes of 1.8 s and 0.17 s). The outcome is the
  change in the margin between the relevant passages and the best wrong passage. Selected
  columns are compared with random ones.
- **Exact split of each decision over columns.** Both scores divide over the 768 columns
  with no approximation. For cosine, the margin between a relevant passage y⁺ and a wrong
  passage y⁻ is Σⱼ q̂ⱼ (ŷ⁺ⱼ − ŷ⁻ⱼ), with hats for unit-length vectors. For ED, each token's
  part of the margin is ‖x − y⁻‖ − ‖x − y⁺‖ = Σⱼ [(xⱼ − y⁻ⱼ)² − (xⱼ − y⁺ⱼ)²] / (‖x − y⁻‖ + ‖x − y⁺‖).
  This gives, per question, which columns and which tokens put the relevant passage ahead
  under each method.
- **Which part of the difference is responsible.** ED with an ED-trained model differs from
  cosine with a cosine-trained model in three ways: all tokens instead of their centre,
  distance instead of angle, and different trained weights. Scoring each model three ways
  (exact ED, distance from the centre, cosine) on the full corpus separates them. The first
  contrast involves one model only, so it has no seed noise at all.

### Stage 6: other settings

- **Scale 20** (two matched pairs exist), where the first look shows a different pattern.
- **The tuned models from the temperature sweep,** when they exist.
- **FEVER, out of domain** (two matched pairs at 128 tokens), where the two groups are not
  balanced: cosine wins on 29 to 32% of the 6,666 questions and ED on 17 to 18%, and the same
  method wins in both seeds for 69% of the questions tied in neither.

### Rules for this analysis

In addition to the rules at the top of this file:

- Labels come from matched pairs only, and are pooled only within one loss scale. Per-pair
  results are always shown beside pooled ones.
- Every selection method is also run on the null labels. A method that finds columns there is
  not trusted on the real ones.
- Test questions are for discovery; the 4,358 dev questions are for one confirmation run.
- Differences are reported with their size and interval, and AUCs beside the noise ceiling.
- Every result states its loss scale, its token limit and the encoder whose vectors it used.
- The encoding and scoring code does not change. Ablations work on copies of cached vectors,
  so `scripts/check_equivalence.py` is not involved. New library functions get unit tests.

### Implementation

| Where | What |
|---|---|
| `src/edgpu/components.py` (new) | Z-transform statistics, per-question summaries, labels from per-query scores |
| `tests/test_components.py` (new) | Z-scored columns have mean 0 and standard deviation 1; summaries equal a plain loop over questions; a planted effect is recovered and shuffled labels give none |
| `scripts/winner_labels.py` (new) | Stage 0. Writes `results/components/labels__<name>.json` |
| `scripts/component_selection.py` (new) | Stages 2 and 3. Writes `results/components/selection__<name>.json` |
| `scripts/component_interpretation.py` (new) | Stage 4. Writes one evidence card per column |
| `scripts/component_ablation.py` (new) | Stage 5 |
| `scripts/evaluate.py` | Options to score the dev questions against the full corpus and to save the rank of each relevant passage |
| `pyproject.toml` | Optional `analysis` group: scikit-learn, spaCy, matplotlib (none is installed today) |
| `results/SUMMARY.md` | A new section once there are numbers |

### Open questions for the mentors

- **Which model's token vectors are "the query matrix"?** Every comparison has two trained
  models. The plan uses three encoders and treats untrained DistilBERT as the shared
  coordinate system. If one of them is what was meant, that one becomes the main analysis.
- **Is a winner meant by NDCG@10, with ties left out?** 41 to 43% of questions are ties.
- **Should the z-statistics pool all tokens,** so that long questions weigh more, as planned?
- **Which loss scales define the two models,** given that the pattern changes with the scale?
  The plan starts at scale 100, where four matched pairs exist, and moves to the tuned models
  after the sweep.

### What was done

The plan above was carried out as written, with the changes listed here. Stage by stage:

| Stage | Script | Outcome |
|---|---|---|
| 0 | `winner_labels.py` | Pilot numbers reproduced, except same-method agreement (47.6 to 52.5%, pilot 49 to 53%). A rank-based outcome (mean log2 rank of the two correct passages) was added; it names the same winner as NDCG@10 for 83% of non-tied questions |
| 1 | `components.py`, `encode_queries.py` | Features for test, dev and train questions, three encoders |
| 2 | `component_selection.py` | Two features pass all four conditions at scale 100 (means of columns 179 and 545); the classifier predicts the winner with cross-validated AUC 0.586. Plain question properties alone reach 0.579 (test questions) |
| 3 | `component_confirmation.py` | Run once per loss scale on the 4,358 dev questions after the frozen file was written: classifier AUC 0.595 (scale 100) and 0.644 (scale 20), pattern of differences confirmed, both columns keep their sign but do not stand out from labels without a method difference (checks added afterwards, `component_controls.py`) |
| 4 | `component_interpretation.py`, `component_meaning.py` | No single column has a specific meaning. The classifier's direction leans towards person-name and split-word tokens (token AUC 0.89; its best rule explains 21% of its variance); at question level the difference is modest |
| 5 | `component_ablation.py` | Distance instead of angle helps every model; all tokens instead of their centre helps mainly the ED-trained models at scale 100; ED-trained weights are not better on their own |
| 6 | `component_selection.py --setting scale20 / fever` | Scale 20 confirmed on dev with a different pattern (longer questions, smaller share of capitalised and named-entity pieces); FEVER fails its controls and is not interpretable |

Changes from the plan, and why:

- **Plain properties of the question were added as a fourth family of features** (counts and
  shares of names, split words, parts of speech, rarity, question word, comparison or bridge;
  `components.question_properties`). They test the mentors' hypothesis directly, and they turned
  out to carry most of what the columns know about the winner (on dev the classifier keeps AUC
  0.542 beyond them).
- **Controls added after the confirmation** (`component_controls.py`): every same-method label,
  ED models against cosine models they were never paired with, and each model's own outcome
  against the classifier. They were added because the verifiers found that same-method labels
  are not pure noise: two training runs of one method also differ reproducibly in which
  questions they win, so the shuffled-label band alone understates the bar. The frozen file and
  its verdicts were not changed.
- **The interpretation criterion was replaced twice before the reported columns were known**
  (at 16:35 and 17:25 on 2026-12-03, logged in `runs/component-analysis/STATUS.md`). The
  plan's AUC verdict called 552 of 768 arbitrary columns "clear", and the first replacement was
  not calibrated either. The criterion used in the end:
  a column has a specific meaning only if its best description is in the top 5% of all 768
  columns; a direction only if it beats 200 random directions. The verifiers then showed that
  directions shaped like the data are a harder reference; the conclusion rests on the
  pre-named PERSON and split-word properties, which beat every reference tried.
- **Trees' threshold from 50 label shuffles** instead of the module default of 10 (a 10-shuffle
  threshold was too lenient, about 17% false selections; an earlier note had said 40). The elastic net was left at
  l1_ratio 0.5 although it repeats the lasso at this effect size.
- **Stage 5 comparisons** use random columns matched on spread and fit each question's margin
  out before comparing winners, because both uncorrected versions were shown to be biased.
- **Scale 20 was frozen and confirmed like scale 100**, by a run started before the scale-100
  confirmation and not changed afterwards. Its confirmation ran after the scale-100 one.
- **Not done:** the tuned models (no temperature sweep yet); selection with the rank-based
  outcome (computed in stage 0, not used for selection); ICA axes (PCA axes were run; ICA axes
  were found to depend on the FastICA seed).
- **Assumed, not confirmed with the mentors:** the four defaults in the open questions above.

Caveats that belong with every number: the label of one pair is mostly training luck; about a
quarter of the dev questions share a correct passage or similar wording with a test question
(without them the dev AUC is 0.591); same-method labels pick up some of the same columns on
dev, so single-column claims are weaker than the classifier and the pattern.

## 5. Documents as clouds

### In plain language

Until now only the question is a cloud of token vectors; each document is one averaged
vector. `--sim ed-cloud` keeps the document as a cloud too and scores with the energy
distance between the two clouds. The formulas, the kernel and the cost are in
[`gpu_plan.md`](gpu_plan.md), section 7. The code was merged on 2026-12-06 and the first
experiments below were run the same day: results in
[`../results/SUMMARY.md`](../results/SUMMARY.md) section 9. On the 50,000-passage subset the
two document-cloud models are ahead of the ED and cosine models with the same seed by 0.012 to
0.016 NDCG@10. Not done yet: the full corpus (two stages, below) and loss scale 20.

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
