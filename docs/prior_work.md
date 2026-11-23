# Prior work: what Gokul Natesan's report did

Source: *Energy Distance Investigation to Improve Computational Cost of LLMs* (Gokul Natesan,
Columbia), plus the code and stored results in the public repositories listed at the end.

## In plain language

A retrieval system has to rank documents for a question. The usual method turns the question
into one vector and each document into one vector, then ranks by cosine similarity (how
closely the two vectors point in the same direction). ColBERT-style methods keep many vectors
per text and are more accurate but much more expensive.

The report tests a middle path. The question is kept as a cloud of vectors, one per token.
Each document stays as a single vector. The two are compared with **energy distance**, a
statistical distance between two sets of points:

```
D² = 2 · (average distance from a question token to the document)
       − (average distance between two question tokens)
       − (average distance between two document points, which is 0 for a single point)
```

A small D² means a good match, so the retrieval score is −D².

The report trains two copies of the same small model on HotpotQA, one to rank with cosine and
one to rank with energy distance, and compares them. The outcome is a near tie overall, with
energy distance ahead on long questions.

## Setup

| | |
|---|---|
| Dataset | BEIR HotpotQA. Multi-hop Wikipedia questions; every question has exactly two relevant passages. 170,000 train pairs, 5,447 dev queries, 7,405 test queries, 5.23M passages. |
| Model | `distilbert-base-uncased` (67M parameters). Chosen because it fits a 16 GB V100 and had not been fine-tuned with any particular similarity. |
| Query representation | All token vectors from the last layer, including `[CLS]` and `[SEP]`, not normalised. |
| Document representation | Mean of the token vectors of `title + " " + text`. |
| Loss | MultipleNegativesRankingLoss: for each question, its gold passage must outscore the other passages in the batch (cross-entropy over `scale × score`). |
| Hyperparameters (report Table I) | batch 16, max sequence length 128, Adam, weight decay 0.01, 10% warmup, gradient clip 1.0, mixed precision, best checkpoint by dev NDCG@10. |
| Metric | NDCG@k from the MTEB retrieval evaluator (a 0-to-1 score for how high the relevant passages appear in the top k). |
| Hardware | One NVIDIA V100 16 GB on Columbia's Terremoto cluster. |

Because energy distance is small for good matches and the loss and the top-k heap both want
large scores for good matches, the sign is flipped in training and in evaluation.

## Results in the report

Validation NDCG@10 (20% of dev: 1,089 queries, 2,160 relevant passages only), 10 epochs:

| lr / scale | ED s20 | ED s50 | ED s100 | ED s200 | Cos s20 | Cos s50 | Cos s100 | Cos s200 |
|---|---|---|---|---|---|---|---|---|
| 1e-5 | 0.9293 | 0.9263 | 0.9279 | **0.9297** | 0.9177 | 0.9281 | 0.9275 | 0.9281 |
| 2e-5 | 0.9254 | 0.9246 | 0.9274 | 0.9267 | 0.9219 | 0.9316 | 0.9286 | **0.9329** |
| 3e-5 | 0.9249 | 0.9230 | 0.9195 | 0.9259 | 0.9203 | 0.9252 | 0.9234 | 0.9248 |

Test subset (all 7,405 test queries, their relevant passages, and distractors up to 50,000 passages):

| Model | NDCG@1 | NDCG@5 | NDCG@10 | Eval time (s) |
|---|---|---|---|---|
| ED, 5 epochs, lr 3e-5 | 0.82593 | 0.74766 | 0.77100 | |
| Cosine, 5 epochs, lr 2e-5 | 0.83714 | 0.76573 | 0.78821 | |
| ED, 10 epochs, lr 1e-5, scale 200 | 0.85591 | 0.78146 | 0.80377 | 46,913.08 |
| Cosine, 10 epochs, lr 2e-5, scale 200 | 0.86833 | 0.78505 | 0.80683 | 69.80 |
| **ED, 10 epochs, lr 2e-5, scale 100** | 0.87306 | 0.79061 | 0.81002 | 41,587.92 |
| **Cosine, 10 epochs, lr 2e-5, scale 100** | 0.86212 | 0.78589 | 0.80751 | 70.99 |

Full test set (7,405 queries against all 5.23M passages):

| Model | NDCG@1 | NDCG@5 | NDCG@10 | Eval time (s) |
|---|---|---|---|---|
| ED, 10 epochs, lr 1e-5, scale 200 | 0.52546 | 0.46390 | 0.49259 | 5,899.00 |
| Cosine, 10 epochs, lr 2e-5, scale 200 | 0.54679 | 0.47753 | 0.50690 | 5,183.98 |

The report's conclusion: energy distance is competitive with cosine, and after optimisation
its evaluation is 13.8% slower on the full test set.

## Later results stored in the repository

`gnatesan/energy-distance/results/` holds runs made after the report (mteb 1.3.1, full corpus):

| Queries | ED, lr 2e-5, scale 100 (NDCG@10) | Cosine, lr 2e-5, scale 20 (NDCG@10) |
|---|---|---|
| All 7,405 test queries | 0.52638 (5,896 s) | 0.52899 (5,201 s) |
| Queries longer than 20 words | **0.54238** | 0.49953 |
| Queries shorter than 13 words | 0.55250 | **0.59209** |

This is the pattern mentioned in the meeting: energy distance helps on long, detailed
questions and costs accuracy on short ones. Note that the two models in this table were
trained at different loss scales (100 and 20). Our experiments trace the pattern to that
difference, not to energy distance: see `results/SUMMARY.md`, section 3.

## How the prior code computes the score

Read from `gnatesan/mteb-evaluator`, `mteb/evaluation/evaluators/utils.py`
(`energy_distance` and `ed_calc`), and copied unchanged into `src/edgpu/prior_impl.py` so
our kernel is tested and timed against it.

- Cross term: `‖x‖² + ‖y‖² − 2·x·y` through `torch.einsum`, clamp at 0, square root, masked
  mean over tokens. About five float32 tensors of shape [queries, tokens, documents] are alive
  at once.
- Query self term: explicit differences in a [queries, tokens, tokens, 768] tensor, divided by
  the number of token pairs including the zero diagonal. It is recomputed for every
  (query batch, corpus chunk) pair.
- Queries are padded to the longest in their batch and are not sorted by length.
- Top-k: `torch.topk` per chunk, then every (score, document) pair goes through a Python heap.
- Each 50,000-passage corpus chunk is copied to the GPU once per query batch.

## Points to confirm with Gokul

1. **Sequence length.** The report says 128. The public training script does not set it, and
   the library default for this model is 512. We ran both, and accuracy does not tell them
   apart.
2. **Table VII timings.** 41,588 s and 46,913 s for energy distance on 50,000 passages cannot
   be compared with the 70 s cosine runs: the report's own full-corpus run, with 100 times as
   many passages, took 5,899 s, so the subset timings predate its optimisations. The
   repository's instructions also run cosine in a separate environment with stock libraries.
3. **Table VIII vs the stored results.** The full-corpus numbers in the report match none of
   the stored result files, which come from later retrains.
4. **Distractor order.** The 50,000-passage subset takes the lowest passage IDs in *string*
   order (`"1000"`, `"10000001"`, ...). We reproduce that rule.
5. **Loss scale.** The scale was changed by editing the library file; each checkpoint's scale
   is recorded only in its folder name.
6. **Three forward passes.** The training loss ran each question through the model three
   times (pooled vector, token vectors, attention mask), with different dropout each time. We
   use one pass.
7. **Checkpoints.** None are public. They exist only at cluster paths under `/moto/home/ggn2104/`.

## Where things are

| Repository | What it holds |
|---|---|
| `gnatesan/energy-distance` | Report PDF, training and evaluation scripts (`notebooks/`), stored results |
| `gnatesan/mteb-evaluator` | MTEB 1.3.1 fork with the energy distance scoring loop |
| `gnatesan/sentence-transformers-energydistance` | sentence-transformers 2.8 fork: token-level `encode`, energy distance loss |
| `gnatesan/sentence-transformers-3.4.1`, `gnatesan/mteb-1.34.14`, `gnatesan/beir` | Newer forks used after the report |
| `gkermit/energy-distance` | Earliest version of the project (ArguAna), superseded |
