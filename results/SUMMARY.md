# Results summary

Energy distance (ED) against cosine similarity for retrieval on HotpotQA, and CPU against GPU
for computing it. Run from 2026-11-14 to 2026-11-18 on one workstation: Intel i9-10920X
(12 cores), NVIDIA RTX 2080 Ti (11 GB), NVIDIA TITAN V (12 GB), PyTorch 2.10.0+cu128, driver
535.230.02.

Every number comes from a JSON file in this folder; this page is written by hand from them.
The same runs, with loss curves, are on the
[W&B dashboard](https://forge.coreweave.com/wandb/rjl2194-columbia-university/energy-distance-gpu).
NDCG@10 is a 0-to-1 score for how near the top the two correct passages appear among the
first ten results.

## In short

1. **The prior report replicates.** All of our models are within 0.006 NDCG@10 of the report
   on its 50,000-passage test subset.
2. **ED and cosine are tied.** Compared seed by seed on the full 5.23M-passage corpus, ED
   minus cosine is between 0.000 and +0.005, while two seeds of the same configuration differ
   by up to 0.016.
3. **The prior work's "ED wins on long questions" pattern comes from the loss scale.** It
   compared ED trained at scale 100 with cosine trained at scale 20. Training cosine at scale
   20 reproduces the pattern; with both at scale 100 it is absent.
4. **The GPU gives the same accuracy as the CPU.** The only differing top-10 lists are
   near-ties inside float32 round-off.
5. **ED scoring is fast on the GPU:** 1.8 s for 7,405 queries × 50,000 passages, against
   15.5 s on the CPU and 14 to 18 s for the prior scoring loop on the same GPU. End to end ED
   costs 3 to 4% more than cosine, because encoding the text dominates both.
6. **A 512-token limit is not reliably better than 128.** It is higher with one seed and
   lower with the other.

## 1. Models

Nine models, all fine-tuned from `distilbert-base-uncased` with the prior report's recipe:
in-batch negatives, batch 16, 10 epochs (106,250 steps), AdamW at lr 2e-5, weight decay 0.01,
10% warm-up, gradient clip 1.0, float16 autocast with the distance math in float32. The best
epoch is chosen on `dev20` (1,089 dev queries and their 2,155 relevant passages).

| Model | Method | Loss scale | Token limit | Seed | Trained on | Training time | Best dev NDCG@10 |
|---|---|---|---|---|---|---|---|
| `ed-lr2e-05-s100` | ED | 100 | 128 | 42 | TITAN V | 1 h 40 | 0.93566 |
| `ed-lr2e-05-s100-seed43` | ED | 100 | 128 | 43 | TITAN V | 1 h 41 | 0.93353 |
| `ed-lr2e-05-s100-L512` | ED | 100 | 512 | 42 | TITAN V | 1 h 56 | 0.93311 |
| `ed-lr2e-05-s100-L512-seed43` | ED | 100 | 512 | 43 | TITAN V | 1 h 55 | 0.93106 |
| `cos-lr2e-05-s100` | cosine | 100 | 128 | 42 | 2080 Ti | 1 h 46 | 0.93367 |
| `cos-lr2e-05-s100-seed43` | cosine | 100 | 128 | 43 | 2080 Ti | 1 h 45 | 0.93009 |
| `cos-lr2e-05-s100-L512` | cosine | 100 | 512 | 42 | 2080 Ti | 2 h 07 | 0.93381 |
| `cos-lr2e-05-s100-L512-seed43` | cosine | 100 | 512 | 43 | 2080 Ti | 2 h 05 | 0.93123 |
| `cos-lr2e-05-s20-L512` | cosine | 20 | 512 | 42 | 2080 Ti | 2 h 07 | 0.92921 |

ED models were all trained on the TITAN V and cosine models on the 2080 Ti, so that two runs
could go in parallel. Method and training GPU are therefore confounded; whether the GPU model
changes a training outcome has not been tested. The prior report has 0.9274 (ED) and 0.9286
(cosine) on its own dev sample for lr 2e-5, scale 100.

## 2. Accuracy

NDCG@10, seed 42 / seed 43.

| Test set | Models | ED | Cosine |
|---|---|---|---|
| 7,405 queries × 50,000 passages | Prior report, Table VII | 0.81002 | 0.80751 |
| | Ours, 128 tokens | 0.80460 / 0.80707 | 0.80537 / 0.80391 |
| | Ours, 512 tokens | 0.81069 / 0.80666 | 0.80944 / 0.80450 |
| 7,405 queries × 5,233,329 passages | Prior work, stored results | 0.52638 | 0.52899 (scale 20) |
| | Ours, 128 tokens | 0.51329 / 0.51544 | 0.51103 / 0.51206 |
| | Ours, 512 tokens | 0.52303 / 0.50673 | 0.51791 / 0.50677 |
| | Ours, 512 tokens, cosine at scale 20 | | 0.51957 |

A seed fixes the order of the training batches, which is the same for both methods, so the
methods are compared seed by seed. ED minus cosine:

| Test set | 128 tokens, seed 42 | 128, seed 43 | 512, seed 42 | 512, seed 43 |
|---|---|---|---|---|
| 50,000 passages | −0.0008 | +0.0032 | +0.0013 | +0.0022 |
| Full corpus | +0.0023 | +0.0034 | +0.0051 | −0.0000 |

- **Tie.** No gap between the methods exceeds 0.005, and over the queries the 95% interval of
  each full-corpus gap includes zero.
- **Seeds move both methods together.** At 512 tokens seed 42 beats seed 43 by 0.016 (ED) and
  0.011 (cosine) on the full corpus. At 128 tokens the two seeds differ by 0.002 and 0.001.
- **Token limit.** 512 minus 128 on the full corpus is +0.010 (ED) and +0.007 (cosine) with
  seed 42, and −0.009 and −0.005 with seed 43. 24% of the relevant passages are longer than
  128 tokens, but the limit has no consistent effect, and accuracy cannot tell us which limit
  the report used (it states 128; its public training script implies 512).
- **Against the prior work.** We are within 0.006 of the report on its test subset and 0.003
  to 0.022 below the prior full-corpus results, which come from later training runs.

All metrics (NDCG@1 / @5 / @10, Recall@100):

| Model | 50,000 passages | Full corpus |
|---|---|---|
| `ed-lr2e-05-s100` | 0.86455 / 0.78360 / 0.80460, 0.95024 | 0.55719 / 0.48683 / 0.51329, 0.74355 |
| `ed-lr2e-05-s100-seed43` | 0.86739 / 0.78620 / 0.80707, 0.95017 | 0.55989 / 0.48842 / 0.51544, 0.74045 |
| `ed-lr2e-05-s100-L512` | 0.87211 / 0.79093 / 0.81069, 0.95152 | 0.56786 / 0.49607 / 0.52303, 0.75240 |
| `ed-lr2e-05-s100-L512-seed43` | 0.86307 / 0.78442 / 0.80666, 0.95219 | 0.54747 / 0.47890 / 0.50673, 0.73889 |
| `cos-lr2e-05-s100` | 0.86482 / 0.78529 / 0.80537, 0.94936 | 0.55327 / 0.48442 / 0.51103, 0.74639 |
| `cos-lr2e-05-s100-seed43` | 0.86320 / 0.78237 / 0.80391, 0.95010 | 0.56043 / 0.48475 / 0.51206, 0.74571 |
| `cos-lr2e-05-s100-L512` | 0.86766 / 0.78820 / 0.80944, 0.95118 | 0.56286 / 0.49083 / 0.51791, 0.74639 |
| `cos-lr2e-05-s100-L512-seed43` | 0.85861 / 0.78378 / 0.80450, 0.95361 | 0.54774 / 0.47821 / 0.50677, 0.74470 |
| `cos-lr2e-05-s20-L512` | 0.83997 / 0.77502 / 0.79678, 0.94828 | 0.55827 / 0.49302 / 0.51957, 0.74308 |

## 3. By question length

Full corpus, ED minus cosine in NDCG@10, both models at loss scale 100, same seed.

| Queries | n | 128, seed 42 | 128, seed 43 | 512, seed 42 | 512, seed 43 | Prior work |
|---|---|---|---|---|---|---|
| under 13 words | 2,338 | +0.0161 | +0.0101 | +0.0198 | +0.0174 | −0.040 |
| 13 to 20 words | 3,751 | −0.0082 | −0.0021 | −0.0048 | −0.0107 | |
| over 20 words | 1,316 | +0.0075 | +0.0072 | +0.0074 | −0.0006 | +0.043 |

- ED leads on short questions in all four pairs. Averaged over seeds the 95% interval over
  queries is +0.006 to +0.021 at 128 tokens and +0.011 to +0.026 at 512.
- ED trails on mid-length questions in all four pairs, and there is nothing consistent above
  20 words.
- The prior work's pattern (ED far behind on short questions, far ahead on long ones) does not
  appear.

**Loss scale.** The prior work's stored results compare ED trained at loss scale 100 with
cosine trained at scale 20. NDCG@10 by question length for the 512-token, seed-42 models:

| Model | All | Under 13 words | 13 to 20 words | Over 20 words |
|---|---|---|---|---|
| Cosine, scale 20 | 0.5196 | 0.5810 | 0.4913 | 0.4911 |
| Cosine, scale 100 | 0.5179 | 0.5249 | 0.5076 | 0.5349 |
| ED, scale 100 | 0.5230 | 0.5446 | 0.5028 | 0.5423 |
| Prior work: cosine, scale 20 | 0.5290 | 0.5921 | | 0.4995 |
| Prior work: ED, scale 100 | 0.5264 | 0.5525 | | 0.5424 |

- Against cosine at scale 20, ED is 0.036 behind under 13 words (95% interval −0.047 to
  −0.026) and 0.051 ahead over 20 words (+0.037 to +0.065). The prior work has −0.040 and
  +0.043, so the pattern is reproduced.
- The effect is in the cosine model: at scale 20 it is 0.056 better on short questions and
  0.044 worse on long ones than at scale 100, with the same overall score.
- The pattern therefore reflects the loss scale, not energy distance. ED at scale 20 has not
  been trained, and the scale-20 cosine model has one seed.

## 4. CPU vs GPU

Four paths per sample: a float64 reference that loops over (query, passage) pairs, the fast
kernel on the CPU, the same kernel on the GPU with the same vectors, and the GPU for both
encoding and scoring. 128-token models.

| Sample | Model | NDCG@1/5/10 | Top-10 lists, CPU vs GPU | Largest score error vs float64 |
|---|---|---|---|---|
| `tiny` (50 × 100) | untrained, ED, cosine | identical | 50/50 identical | 1e-5 (ED), 1e-6 (cosine) |
| `small` (50 × 1,000) | untrained, ED, cosine | identical | 50/50 identical; one near-tie for the ED model scored with cosine | 2e-5 (ED), 1e-6 (cosine) |
| `report50k` | ED model, ED scoring | identical | 7,389/7,405 identical, 16 near-ties | 9e-6 |
| `report50k` | cosine model, cosine scoring | identical | 7,403/7,405 identical, 2 near-ties | 4e-7 |
| `report50k` | untrained | differ by at most 0.00003 | 7,399/7,405 (cosine), 7,402/7,405 (ED) | 1e-5 (ED), 7e-7 (cosine) |

"Identical" means equal to five decimals. A near-tie is a pair of passages whose exact scores
are closer together than float32 round-off, so two processors that add in a different order
can rank them either way. Every differing list was checked in float64 and none had another
cause. On `report50k` the float64 reference ran on 20 sampled queries; the CPU and GPU kernels
were compared on all 7,405. The kernel also matches the prior work's own `energy_distance`
function to 1e-4 in a unit test.

On `tiny` and `small` the trained models score NDCG@10 0.989 and 0.968 (ED) and 0.990 and
0.962 (cosine). With 50 queries these samples check the machinery; they cannot separate the
methods.

## 5. Runtime

7,405 queries × 50,000 passages, float32, encoding batch 128, 128 queries per scoring batch.
Scoring is the median of 5 runs after a warm-up (3 for the prior loop); encoding is one pass.
Values are for the 128-token / 512-token models.

| Stage | CPU (12 threads) | RTX 2080 Ti | TITAN V |
|---|---|---|---|
| Encode queries | 30.1 / 32.2 s | 3.4 / 3.4 s | 3.4 / 3.5 s |
| Encode passages | 415.8 / 562.3 s | 46.1 / 55.9 s | 43.9 / 54.1 s |
| ED scoring + top-k, ours | 15.5 / 16.6 s | 1.77 / 1.79 s | 1.68 / 1.79 s |
| ED scoring + top-k, prior loop | not run | 17.7 / 17.8 s | 17.5 / 14.3 s |
| Cosine scoring + top-k | 1.87 / 1.98 s | 0.17 / 0.17 s | 0.17 / 0.18 s |
| Peak GPU memory, ours / prior loop | | 2.3 / 9.2 GiB | 2.3 / 9.2 GiB |

- **GPU vs CPU, same code:** 9 to 10× for scoring and for encoding.
- **Ours vs the prior scoring loop, same GPU:** 8 to 10× faster with a quarter of the memory.
  The prior loop is the prior work's `energy_distance` function driven the way its evaluator
  drives it (unsorted batches of 128, top-1,001 through a Python heap); its time varied between
  sessions on the TITAN V. Both give the same NDCG.
- **ED vs cosine:** scoring adds about 1.9 s for ED and 0.3 s for cosine to 49 to 59 s of
  encoding, so ED costs about 3% more end to end. Our cosine scoring is not tuned (it
  re-normalises the passages for every batch).
- **Encoding is 96% of the time** spent encoding and scoring on the GPU.

Full corpus (7,405 queries × 5,233,329 passages), one pass, ED models on the TITAN V and
cosine models on the 2080 Ti:

| Stage | 128 tokens | 512 tokens |
|---|---|---|
| Encode passages | 77 to 79 min (1,105 to 1,129 per second) | 88 to 92 min (949 to 988 per second) |
| ED scoring + top-k | 185 s | 185 s |
| Cosine scoring + top-k | 15 s | 15 s |

## Next steps

1. **ED at loss scale 20**, to see whether the loss scale shifts ED across question lengths
   the way it shifts cosine.
2. **A training-GPU control:** one model retrained on the other GPU with the same seed, to
   see whether the GPU model matters.
3. **A second dataset:** ArguAna for long queries without retraining, or FEVER, where the
   prior work has ED behind (0.427 vs 0.488).
4. **Faster encoding,** since it is 96% of the time.

## Reproduce

```bash
uv run python scripts/train.py --sim ed --scale 100 --device cuda:0 --out models/ed-lr2e-05-s100
uv run python scripts/evaluate.py --subset report50k --model models/ed-lr2e-05-s100 --sim ed --device cuda:1
uv run python scripts/evaluate.py --subset full --model models/ed-lr2e-05-s100 --sim ed --device cuda:0
uv run python scripts/check_equivalence.py --subset tiny small --model models/ed-lr2e-05-s100
uv run python scripts/check_equivalence.py --subset report50k --model models/ed-lr2e-05-s100 --skip-cpu-encode
uv run python scripts/benchmark.py --model models/ed-lr2e-05-s100 --methods ed ed-prior --cpu-encode-max-docs 50000
uv run python scripts/by_query_length.py --subset full --name both-seeds \
    --ed-model models/ed-lr2e-05-s100 models/ed-lr2e-05-s100-seed43 \
    --cos-model models/cos-lr2e-05-s100 models/cos-lr2e-05-s100-seed43
```

Other seeds, the 512-token limit and loss scale 20 use `--seed 43`, `--max-seq-len 512` (for
training and evaluation) and `--scale 20`.
