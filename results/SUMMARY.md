# Results summary

Run on 2026-11-14 on `laputa` (i9-10920X, RTX 2080 Ti, TITAN V; torch 2.10.0+cu128, driver
535.230.02); the full-corpus runs in section 4 are from 2026-11-16. Every number below comes
from a JSON file in this folder. This page is written by hand from those files.

## In short

1. **The report's result replicates.** Our retrained energy distance (ED) and cosine models
   both reach about 0.805 NDCG@10 on the report's 50,000-passage test subset. The report has
   0.810 and 0.808. The two methods are tied, as in the report.
2. **The GPU gives the same accuracy as the CPU.** NDCG is identical to five decimals on the
   50-query samples and on the 50,000-passage subset with the trained models. The few top-10
   lists that differ are near-ties inside float32 round-off.
3. **The GPU makes energy distance cheap.** Scoring 7,405 queries against 50,000 passages
   takes 1.8 s on one GPU, against 15.5 s on the CPU and 17.7 s for the prior scoring loop on
   the same GPU. Energy distance now costs about 3% more than cosine end to end, because
   encoding the text (about 50 s) dominates both.
4. **On the full 5.23M-passage corpus ED is 0.002 to 0.003 NDCG@10 ahead in both training
   seeds**, which is about the size of the variation between seeds. The prior work's pattern
   of ED winning on long questions and losing on short ones does not reproduce: averaged over
   two seeds, ED leads on questions under 13 words by 0.013.

## 1. Replication

NDCG@10 is a 0-to-1 score for how near the top the two correct passages appear among the
first ten results.

### Training

Two models fine-tuned from `distilbert-base-uncased` with the report's recipe (10 epochs,
batch 16, lr 2e-5, scale 100, max 128 tokens). Dev sample: 1,089 queries and their 2,155
relevant passages.

| Model | Best dev NDCG@10 | Epoch | Training time | Report, same settings |
|---|---|---|---|---|
| ED, seed 42 | 0.93566 | 9 | 1 h 41 min (TITAN V) | 0.9274 |
| ED, seed 43 | 0.93353 | 10 | 1 h 41 min (TITAN V) | 0.9274 |
| Cosine, seed 42 | 0.93367 | 10 | 1 h 46 min (2080 Ti) | 0.9286 |
| Cosine, seed 43 | 0.93009 | 10 | 1 h 45 min (2080 Ti) | 0.9286 |

Our dev sample is a different random 20% of the dev set than the report's, so these are
comparable but not the same questions. Per-epoch values are in `training/`.

### The report's test subset: 7,405 queries × 50,000 passages

| | NDCG@1 | NDCG@5 | NDCG@10 | Recall@100 |
|---|---|---|---|---|
| ED, ours | 0.86455 | 0.78360 | 0.80460 | 0.95024 |
| ED, report (Table VII) | 0.87306 | 0.79061 | 0.81002 | |
| difference | −0.00851 | −0.00701 | −0.00542 | |
| Cosine, ours | 0.86482 | 0.78529 | 0.80537 | 0.94936 |
| Cosine, report (Table VII) | 0.86212 | 0.78589 | 0.80751 | |
| difference | +0.00270 | −0.00060 | −0.00214 | |

The rows above are seed 42. A second seed, trained the same way on 2026-11-16:

| | NDCG@1 | NDCG@5 | NDCG@10 | Recall@100 |
|---|---|---|---|---|
| ED, seed 43 | 0.86739 | 0.78620 | 0.80707 | 0.95017 |
| Cosine, seed 43 | 0.86320 | 0.78237 | 0.80391 | 0.95010 |

All four models are within 0.006 NDCG@10 of the report. ED minus cosine is −0.0008 with
seed 42 and +0.0032 with seed 43, and the same method moves by 0.0015 to 0.0025 between
seeds, so on this subset the two methods are indistinguishable. In the report ED is 0.0025
ahead. Known differences from the report's training: new random seeds, one forward pass per
query instead of three, and a maximum sequence length of 128 (the report states 128, its
public script implies 512).

### The small samples

50 test queries; each model scored with its own similarity. Identical on CPU and GPU.

| Sample | ED NDCG@1 / @5 / @10 | Cosine NDCG@1 / @5 / @10 |
|---|---|---|
| `tiny`: 100 passages (gold only) | 1.00000 / 0.98499 / 0.98936 | 0.98000 / 0.98981 / 0.98981 |
| `small`: 1,000 passages | 1.00000 / 0.96492 / 0.96846 | 0.98000 / 0.95083 / 0.96226 |

With 50 queries, one query is worth 0.02 at NDCG@1, so these samples verify the machinery
but cannot separate the two methods.

### By query length (extra, not in the original plan)

The prior work's later full-corpus results show ED ahead on long questions (+0.043 NDCG@10
above 20 words) and behind on short ones (−0.040 below 13 words). The same split on our
models, on the 50,000-passage subset:

| Queries | n | ED | Cosine | ED − cosine | 95% interval |
|---|---|---|---|---|---|
| all | 7,405 | 0.80460 | 0.80537 | −0.00077 | −0.0045 to +0.0029 |
| under 13 words | 2,338 | 0.82232 | 0.82572 | −0.00340 | −0.0093 to +0.0026 |
| 13 to 20 words | 3,751 | 0.78532 | 0.78694 | −0.00162 | −0.0071 to +0.0038 |
| over 20 words | 1,316 | 0.82808 | 0.82175 | +0.00633 | −0.0027 to +0.0153 |

The direction matches the prior work, but every interval includes zero, so on this subset
the differences are not distinguishable from chance. The interval covers which questions
were sampled; it does not cover variation between training runs.

## 2. CPU vs GPU

Four paths per sample: a float64 reference that loops over (query, passage) pairs, the fast
kernel on the CPU, the same kernel on the GPU with the same vectors, and the GPU for both
encoding and scoring. Files in `equivalence/`.

| Sample | Model | NDCG@1/5/10 | Top-10 lists, CPU vs GPU | Largest score error vs float64 |
|---|---|---|---|---|
| `tiny` | base / ED / cosine | identical to 5 decimals | 50/50 identical | 1e-5 (ED), 9e-7 (cosine) |
| `small` | base / ED / cosine | identical to 5 decimals | 50/50 identical; one near-tie when the ED model is scored with cosine | 2e-5 (ED), 9e-7 (cosine) |
| `report50k` | ED model, ED scoring | identical to 5 decimals | 7,389/7,405 identical, 16 near-ties | 9e-6 |
| `report50k` | cosine model, cosine scoring | identical to 5 decimals | 7,403/7,405 identical, 2 near-ties | 4e-7 |
| `report50k` | base model | differ by at most 0.00003 | 7,399/7,405 (cosine), 7,402/7,405 (ED) | 1e-5 (ED), 7e-7 (cosine) |

A near-tie is a pair of passages whose exact scores are closer together than float32
round-off, so two processors that add numbers in a different order can rank them either way.
Every differing list was checked in float64; none had a cause other than round-off. On
`report50k` the float64 reference was run on a sample of 20 queries (it is a deliberately
slow loop), and the fast CPU and GPU paths were compared on all 7,405.

Our kernel also matches the prior work's own `energy_distance` function to 1e-4 in a unit
test, and the prior scoring loop gives the same NDCG@10 (0.80460) on `report50k`.

## 3. Runtime

7,405 queries × 50,000 passages, ED-trained model. Median of 5 runs after a warm-up (3 for
the prior loop). Files in `benchmark/`, including the `tiny` and `small` rows.

| Stage | CPU (12 threads) | RTX 2080 Ti | TITAN V |
|---|---|---|---|
| Encode queries | 30.1 s | 3.4 s | 3.4 s |
| Encode passages | 415.8 s | 46.1 s | 43.9 s |
| Batch queries + self term | 0.21 s | 0.18 s | 0.17 s |
| **ED scoring + top-k, ours** | **15.5 s** | **1.77 s** | **1.68 s** |
| ED scoring + top-k, prior loop | not run | 17.7 s | 17.5 s |
| Cosine scoring + top-k | 1.87 s | 0.17 s | 0.17 s |
| Peak GPU memory, ours / prior loop | | 2.3 / 9.2 GiB | 2.3 / 9.2 GiB |
| **Encode + score, total** | **462 s** | **51 s** | **49 s** |

- GPU vs CPU with the same code: 8.8× (2080 Ti) and 9.2× (TITAN V) for scoring, 9× overall.
- Ours vs the prior scoring loop on the same GPU: 10× faster, a quarter of the memory.
- ED vs cosine on the GPU: 1.6 s more out of about 51 s, roughly 3%.
- On `tiny` and `small` our scoring takes a few milliseconds on any device.

The report's 41,588 s (ED) and 71 s (cosine) for this subset were measured on a V100 with
different pipelines for the two methods, so they are not a like-for-like baseline. The prior
loop row above is the fair comparison.

## 4. Full corpus: 7,405 queries × 5,233,329 passages

Same two models, float32, encoding batch 128, max 128 tokens. Files in `full/`.

| | NDCG@1 | NDCG@5 | NDCG@10 | Recall@100 |
|---|---|---|---|---|
| ED, ours, seed 42 | 0.55719 | 0.48683 | 0.51329 | 0.74355 |
| ED, ours, seed 43 | 0.55989 | 0.48842 | 0.51544 | 0.74045 |
| Cosine, ours, seed 42 | 0.55327 | 0.48442 | 0.51103 | 0.74639 |
| Cosine, ours, seed 43 | 0.56043 | 0.48475 | 0.51206 | 0.74571 |
| ED, prior work (stored result, lr 2e-5, scale 100) | 0.57286 | 0.50032 | 0.52638 | 0.74517 |
| Cosine, prior work (stored result, lr 2e-5, scale 20) | 0.56853 | 0.50348 | 0.52899 | 0.74700 |
| ED, report Table VIII (lr 1e-5, scale 200) | 0.52546 | 0.46390 | 0.49259 | |
| Cosine, report Table VIII (lr 2e-5, scale 200) | 0.54679 | 0.47753 | 0.50690 | |

ED is ahead of cosine in both seeds, by 0.0023 and 0.0034 NDCG@10. That is about the size of
the variation between seeds (0.0022 for ED, 0.0010 for cosine), and the 95% interval over
queries for the seed-averaged difference is −0.0012 to +0.0069. Our numbers sit between the
report's Table VIII and the prior work's later stored results.

### By query length

ED minus cosine, NDCG@10. The last two columns average each method over its two seeds per
query before comparing.

| Queries | n | Seed 42 | Seed 43 | Both seeds | 95% interval, both seeds |
|---|---|---|---|---|---|
| all | 7,405 | +0.00226 | +0.00338 | +0.00282 | −0.0012 to +0.0069 |
| under 13 words | 2,338 | +0.01613 | +0.01009 | +0.01311 | +0.0055 to +0.0207 |
| 13 to 20 words | 3,751 | −0.00821 | −0.00214 | −0.00518 | −0.0106 to +0.0003 |
| over 20 words | 1,316 | +0.00748 | +0.00721 | +0.00734 | −0.0024 to +0.0171 |

This does not reproduce the prior work's pattern (ED +0.043 over 20 words, −0.040 under 13).
Here ED leads on short questions in both seeds, and that interval excludes zero. It trails
slightly on mid-length questions, and its lead on long questions has the same size in both
seeds but stays inside the noise. The intervals cover which questions were sampled; two
seeds are too few to put a number on variation between training runs.

### Runtime

One pass each; the two models ran at the same time, one per GPU.

| Stage | ED model (TITAN V) | Cosine model (RTX 2080 Ti) |
|---|---|---|
| Encode 5,233,329 passages | 4,644 s (1,127 per second) | about 4,740 s (1,105 per second, from the log) |
| Scoring + top-k | 185.2 s | 14.9 s |
| Metrics | 3.1 s | 3.1 s |

ED scoring adds about 3 minutes to 77 minutes of encoding, about 4% more than cosine end to
end. The prior work's stored evaluation times for the same corpus are 5,896 s (ED) and
5,201 s (cosine) on a V100 with a different pipeline.

The first cosine run crashed with a GPU out-of-memory error during scoring: chunk sizing
counted the score table but not the passage vectors, so a cosine chunk held 3.4M passages.
The fix is in `retrieve._doc_chunk`; the saved embeddings were then re-scored. Chunk sizes for
energy distance and for the 50,000-passage results above are unchanged.

## 5. Next steps

1. **Faster encoding.** It is 96% of the time at both scales.
2. **A second dataset:** FEVER, where the prior work has ED behind (0.427 vs 0.488), to see
   whether the short-question advantage holds beyond HotpotQA.
3. **More seeds** if the short-question result is going to carry weight in a write-up.

## Reproduce

```bash
uv run python scripts/check_equivalence.py --subset tiny small --model models/ed-lr2e-05-s100
uv run python scripts/check_equivalence.py --subset report50k --model models/ed-lr2e-05-s100 --skip-cpu-encode
uv run python scripts/evaluate.py --subset report50k --model models/ed-lr2e-05-s100 --sim ed --device cuda:1
uv run python scripts/benchmark.py --model models/ed-lr2e-05-s100 --methods ed ed-prior --cpu-encode-max-docs 50000
uv run python scripts/by_query_length.py --ed-model models/ed-lr2e-05-s100 --cos-model models/cos-lr2e-05-s100
uv run python scripts/evaluate_full.py --model models/ed-lr2e-05-s100 --sim ed --device cuda:0
uv run python scripts/by_query_length.py --subset full --name both-seeds \
    --ed-model models/ed-lr2e-05-s100 models/ed-lr2e-05-s100-seed43 \
    --cos-model models/cos-lr2e-05-s100 models/cos-lr2e-05-s100-seed43
```
