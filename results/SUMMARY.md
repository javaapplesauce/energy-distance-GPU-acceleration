# Results summary

Energy distance (ED) against cosine similarity for retrieval on HotpotQA, and CPU against GPU
for computing it. Run from 2026-11-14 to 2026-11-23 on one workstation: Intel i9-10920X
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
2. **At loss scale 100, ED and cosine are tied.** Compared seed by seed on the full
   5.23M-passage corpus, ED minus cosine is between 0.000 and +0.005, while two seeds of the
   same configuration differ by up to 0.016. At loss scale 20 cosine is ahead on the full
   corpus, by 0.008 and 0.023 in the two seeds.
3. **The prior work's "ED wins on long questions" pattern comes from the loss scale of the
   cosine model.** It compared ED trained at scale 100 with cosine trained at scale 20. A
   cosine model trained at scale 20 is 0.056 to 0.074 better on short questions and 0.029 to
   0.044 worse on long ones than one trained at scale 100. ED changes far less with the
   scale, so the pattern appears against either ED model and is absent when cosine is at
   scale 100. Two seeds.
4. **The GPU gives the same accuracy as the CPU.** The only differing top-10 lists are
   near-ties inside float32 round-off.
5. **ED scoring is fast on the GPU:** 1.8 s for 7,405 queries × 50,000 passages, against
   15.5 s on the CPU and 14 to 18 s for the prior scoring loop on the same GPU. End to end ED
   costs 3 to 4% more than cosine, because encoding the text dominates both.
6. **A 512-token limit is not reliably better than 128.** It is higher with one seed and
   lower with the other.
7. **Out of domain, cosine transfers better.** On six other BEIR datasets, without
   retraining, the cosine model is ahead of the ED model with the same seed in 20 of 22
   pairs, by up to 0.069 NDCG@10.
8. **The shape of a query's token cloud does not predict which method wins.** Its top two
   singular values score at chance (AUC 0.48 to 0.55). Its top two singular vectors reach AUC
   0.56 to 0.58, about the same as query length alone. Routing each query to the predicted
   method gains at most 0.005 NDCG@10 on the held-out seed.

## 1. Models

Fourteen models, all fine-tuned from `distilbert-base-uncased` with the prior report's recipe:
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
| `ed-lr2e-05-s20-L512` | ED | 20 | 512 | 42 | TITAN V | 1 h 56 | 0.93113 |
| `cos-lr2e-05-s20-L512-seed43` | cosine | 20 | 512 | 43 | 2080 Ti | 2 h 07 | 0.93107 |
| `ed-lr2e-05-s20-L512-seed43` | ED | 20 | 512 | 43 | TITAN V | 1 h 55 | 0.93119 |
| `cos-lr2e-05-s100-repeat` | cosine | 100 | 128 | 42 | 2080 Ti | 1 h 46 | 0.93367 |
| `cos-lr2e-05-s100-titan` | cosine | 100 | 128 | 42 | TITAN V | 1 h 40 | 0.93304 |

ED models were all trained on the TITAN V and cosine models on the 2080 Ti, so that two runs
could go in parallel. Method and training GPU are therefore confounded. Two controls address
this:

- **Same GPU, same seed: identical.** `cos-lr2e-05-s100-repeat` repeats `cos-lr2e-05-s100` on
  the same 2080 Ti. The two weight files have the same SHA-256 hash, the dev score is the same
  after every epoch, and all 7,405 per-query scores on the full corpus are equal. Training is
  exactly reproducible on one card.
- **Other GPU, same seed: like another seed.** `cos-lr2e-05-s100-titan` is the same cosine
  model trained on the TITAN V. Its dev scores differ from the 2080 Ti run from epoch 2 on.
  On the full corpus it scores NDCG@10 0.51171 against 0.51103, a difference of +0.0007 (95%
  interval over queries −0.004 to +0.005), and 3,959 of the 7,405 queries get a different
  score. A second seed on the same card moves the model about as much: +0.0010, with 4,003
  queries changed.
- **The comparison does not depend on the card.** With both models trained on the TITAN V
  (seed 42, 128 tokens), ED minus cosine on the full corpus is +0.0016 overall, +0.0116 under
  13 words, −0.0072 at 13 to 20 words and +0.0088 over 20 words. With cosine trained on the
  2080 Ti the same four numbers are +0.0023, +0.0161, −0.0082 and +0.0075.

The prior report has 0.9274 (ED) and 0.9286 (cosine) on its own dev sample for lr 2e-5,
scale 100.

## 2. Accuracy

NDCG@10, seed 42 / seed 43.

| Test set | Models | ED | Cosine |
|---|---|---|---|
| 7,405 queries × 50,000 passages | Prior report, Table VII | 0.81002 | 0.80751 |
| | Ours, 128 tokens | 0.80460 / 0.80707 | 0.80537 / 0.80391 |
| | Ours, 512 tokens | 0.81069 / 0.80666 | 0.80944 / 0.80450 |
| | Ours, 512 tokens, both at scale 20 | 0.80615 / 0.80219 | 0.79678 / 0.80120 |
| 7,405 queries × 5,233,329 passages | Prior work, stored results | 0.52638 | 0.52899 (scale 20) |
| | Ours, 128 tokens | 0.51329 / 0.51544 | 0.51103 / 0.51206 |
| | Ours, 512 tokens | 0.52303 / 0.50673 | 0.51791 / 0.50677 |
| | Ours, 512 tokens, both at scale 20 | 0.51152 / 0.50318 | 0.51957 / 0.52602 |

Unless a row says otherwise, both models are at loss scale 100. A seed fixes the order of the
training batches, which is the same for both methods, so the methods are compared seed by
seed. ED minus cosine:

| Test set | 128 tokens, seed 42 | 128, seed 43 | 512, seed 42 | 512, seed 43 | 512, scale 20, seed 42 | 512, scale 20, seed 43 |
|---|---|---|---|---|---|---|
| 50,000 passages | −0.0008 | +0.0032 | +0.0013 | +0.0022 | +0.0094 | +0.0010 |
| Full corpus | +0.0023 | +0.0034 | +0.0051 | −0.0000 | −0.0080 | −0.0228 |

- **Tie at scale 100.** No gap between the methods exceeds 0.005, and over the queries the
  95% interval of each full-corpus gap includes zero.
- **At scale 20 cosine is ahead on the full corpus** in both seeds, by 0.0080 (95% interval
  0.0025 to 0.0136) and 0.0228 (0.0172 to 0.0285). On the 50,000-passage subset the order is the
  other way round, so the subset and the full corpus disagree for these models. The lead comes
  from short questions (section 3).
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
| `ed-lr2e-05-s20-L512` | 0.86293 / 0.78428 / 0.80615, 0.95267 | 0.55152 / 0.48416 / 0.51152, 0.74112 |
| `cos-lr2e-05-s20-L512-seed43` | 0.84875 / 0.78104 / 0.80120, 0.94808 | 0.56462 / 0.49843 / 0.52602, 0.74693 |
| `ed-lr2e-05-s20-L512-seed43` | 0.86185 / 0.78106 / 0.80219, 0.95152 | 0.54517 / 0.47568 / 0.50318, 0.73984 |
| `cos-lr2e-05-s100-repeat` | 0.86482 / 0.78529 / 0.80537, 0.94936 | 0.55327 / 0.48442 / 0.51103, 0.74639 |
| `cos-lr2e-05-s100-titan` | 0.85928 / 0.78193 / 0.80395, 0.94895 | 0.55463 / 0.48462 / 0.51171, 0.74409 |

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
cosine trained at scale 20. NDCG@10 by question length for the 512-token models, seed 42 /
seed 43:

| Model | All | Under 13 words | 13 to 20 words | Over 20 words |
|---|---|---|---|---|
| Cosine, scale 20 | 0.5196 / 0.5260 | 0.5810 / 0.5849 | 0.4913 / 0.5002 | 0.4911 / 0.4948 |
| Cosine, scale 100 | 0.5179 / 0.5068 | 0.5249 / 0.5105 | 0.5076 / 0.4985 | 0.5349 / 0.5237 |
| ED, scale 20 | 0.5115 / 0.5032 | 0.5241 / 0.5106 | 0.4943 / 0.4894 | 0.5384 / 0.5292 |
| ED, scale 100 | 0.5230 / 0.5067 | 0.5446 / 0.5279 | 0.5028 / 0.4878 | 0.5423 / 0.5231 |
| Prior work: cosine, scale 20 | 0.5290 | 0.5921 | | 0.4995 |
| Prior work: ED, scale 100 | 0.5264 | 0.5525 | | 0.5424 |

- **The prior work's pattern is reproduced in both seeds.** Against cosine at scale 20, ED at
  scale 100 is 0.036 and 0.057 behind under 13 words and 0.051 and 0.028 ahead over 20 words.
  The prior work has −0.040 and +0.043. The 95% interval over queries excludes zero each time.
- **The effect is in the cosine model.** At scale 20 it is 0.056 and 0.074 better on short
  questions and 0.044 and 0.029 worse on long ones than at scale 100.
- **ED changes much less, and not in the same direction.** At scale 20 it is 0.020 and 0.017
  lower on short questions than at scale 100, and within 0.007 of it on long ones.
- **With both methods at scale 20,** ED is 0.057 and 0.074 behind under 13 words, 0.047 and
  0.034 ahead over 20 words, and 0.008 and 0.023 behind overall. All of these intervals
  exclude zero.
- **ED's lead on short questions at scale 100 also depends on the scale.** ED at scale 20
  against cosine at scale 100 is level under 13 words (−0.001 and +0.000).
- A likely reason for the different behaviour: an ED score grows with the length of the
  vectors, so the model can absorb a change of scale by learning longer or shorter vectors.
  Cosine ignores vector length, so for cosine the scale is a fixed sharpness of the loss.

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

## 6. Out of domain

HotpotQA-trained models, unchanged, on the test sets of six other BEIR datasets
(`evaluate.py --dataset <name>`). Each ED model is compared with the cosine model of the same
seed and token limit. FEVER has a 5.4M-passage corpus (about 95 minutes of encoding per
model), so only the 128-token models were run on it. The loader was checked against a
published number: the public model `all-MiniLM-L6-v2` scores NDCG@10 0.50167 on ArguAna
here, and 50.17 is the published value.

NDCG@10, ED / cosine:

| Dataset | Queries × passages | 128, seed 42 | 128, seed 43 | 512, seed 42 | 512, seed 43 |
|---|---|---|---|---|---|
| ArguAna | 1,406 × 8,674 | 0.3251 / 0.3562 | 0.2849 / 0.3248 | 0.3362 / 0.3313 | 0.3011 / 0.3265 |
| SciFact | 300 × 5,183 | 0.3998 / 0.4203 | 0.4085 / 0.4078 | 0.3812 / 0.4375 | 0.3910 / 0.4112 |
| NFCorpus | 323 × 3,633 | 0.2055 / 0.2158 | 0.2140 / 0.2299 | 0.1940 / 0.2141 | 0.1947 / 0.2169 |
| FiQA | 648 × 57,638 | 0.1225 / 0.1450 | 0.1093 / 0.1374 | 0.1221 / 0.1275 | 0.1150 / 0.1257 |
| SCIDOCS | 1,000 × 25,657 | 0.1026 / 0.1097 | 0.1062 / 0.1085 | 0.0979 / 0.1010 | 0.1000 / 0.1056 |
| FEVER | 6,666 × 5,416,568 | 0.4029 / 0.4716 | 0.4211 / 0.4703 | not run | not run |

ED minus cosine, with the 95% interval over queries. Bold where the interval excludes zero.

| Dataset | 128, seed 42 | 128, seed 43 | 512, seed 42 | 512, seed 43 |
|---|---|---|---|---|
| ArguAna | **−0.0312** (−0.045 to −0.017) | **−0.0399** (−0.053 to −0.027) | +0.0048 (−0.008 to +0.018) | **−0.0254** (−0.038 to −0.013) |
| SciFact | −0.0205 (−0.053 to +0.012) | +0.0007 (−0.029 to +0.030) | **−0.0564** (−0.089 to −0.023) | −0.0202 (−0.054 to +0.013) |
| NFCorpus | −0.0103 (−0.024 to +0.003) | **−0.0159** (−0.029 to −0.003) | **−0.0201** (−0.035 to −0.005) | **−0.0222** (−0.034 to −0.010) |
| FiQA | **−0.0225** (−0.036 to −0.009) | **−0.0281** (−0.042 to −0.014) | −0.0055 (−0.018 to +0.007) | −0.0107 (−0.024 to +0.003) |
| SCIDOCS | **−0.0071** (−0.014 to −0.001) | −0.0023 (−0.008 to +0.004) | −0.0032 (−0.009 to +0.003) | −0.0056 (−0.012 to +0.001) |
| FEVER | **−0.0687** (−0.076 to −0.061) | **−0.0491** (−0.056 to −0.042) | | |

- **Cosine transfers better.** It is ahead in 20 of 22 pairs. The interval excludes zero in
  12 pairs, every time in cosine's favour. On HotpotQA the same pairs are tied.
- **FEVER has the largest gap,** 0.049 and 0.069. The prior work's stored FEVER results (ED
  0.427, cosine 0.488) show a gap of the same size. Whether those were also HotpotQA-trained
  models is not known from its files.
- **Seeds matter more out of domain.** On ArguAna at 128 tokens the two seeds differ by 0.040
  (ED) and 0.031 (cosine), and again both methods move together.
- **Long queries do not favour ED here.** Every ArguAna query is over 20 words (median 174)
  and cosine leads in three of the four pairs.
- **Loss scale.** The cosine model trained at scale 20 (512 tokens, seed 42) scores 0.3067,
  0.3977, 0.2216, 0.1258 and 0.1100 on the five small datasets, above the scale-100 model on
  two and below it on three.
- The absolute scores are low because the models saw only HotpotQA. They compare the two
  methods; they are not competitive out-of-domain results.

The split by query length is in `results/<dataset>/by_query_length__<name>.json`.

## 7. Predicting the winner per query

Can the SVD of a query's token cloud predict whether ED or cosine scores higher on it? Full
corpus, 128 tokens, loss scale 100. Output of `predict_winner.py` in
`winner_classifier__s100-L128.json` under `full/`.

**Labels.** 1 if the ED model's NDCG@10 is higher than the cosine model's of the same seed,
0 if lower. Ties (3,059 queries with seed 42) are left out of training. Two label sets:
`seed42` (4,346 queries, 50.6% ED wins) and `both-seeds-agree` (1,970 queries whose winner is
the same with both seeds, 51.7% ED wins). Of the 3,217 queries with a winner in both seeds,
only 61.2% have the same winner, so much of who wins is not a property of the query.

**Features.** The SVD of each query's [tokens, 768] matrix, uncentred and centred, from two
models: untrained `distilbert-base-uncased` and `ed-lr2e-05-s100`. Singular vectors have
their signs aligned across queries. The feature sets are [s1, s2] (raw, and divided by the
square root of the token count), [v1, v2] (1,536 numbers), [s1, v1, s2, v2], and length plus
the normalised values. The baseline is log token count and log word count.

**Method.** L2-regularised logistic regression on standardised features, strength chosen by
inner 5-fold cross-validation. Every query is predicted by a model trained on the other four
folds (the same split for every row). Routing sends each query, ties included, to the
predicted method. It is scored on both seeds; seed 43 is the stricter test, since the
`seed42` labels do not use it.

Reference points, NDCG@10 (seed 42 / seed 43): ED alone 0.51329 / 0.51544, cosine alone
0.51103 / 0.51206, a router that always picks the winner 0.58687 / 0.58453. Routing by the
other seed's winner gains +0.0138 / +0.0146 over the better single method; this is a
realistic ceiling, as it keeps only the part of who wins that repeats across seeds.

AUC, range over both label sets and both SVD variants, and the routing gain on seed 43 over
the better single method:

| Features | Untrained, AUC | ED model, AUC | ED model, routing gain on seed 43 |
|---|---|---|---|
| Length only (no SVD) | 0.566 / 0.585 | | |
| [s1, s2] | 0.494 to 0.514 | 0.495 to 0.508 | −0.003 to +0.000 |
| [s1, s2] / sqrt(tokens) | 0.525 to 0.551 | 0.480 to 0.495 | −0.003 to −0.002 |
| [v1, v2] | 0.555 to 0.578 | 0.563 to 0.582 | +0.003 to +0.005 |
| [s1, v1, s2, v2] | 0.557 to 0.571 | 0.562 to 0.581 | +0.003 to +0.005 |
| Length + [s1, s2] / sqrt(tokens) | 0.573 to 0.604 | 0.561 to 0.585 | +0.002 to +0.004 |

Length alone gains +0.0026 and +0.0022 on seed 43 with the two label sets; neither interval
excludes zero.

- **Singular values carry no signal.** With the ED model they are at chance. How far the
  cloud extends along its main directions does not tell the methods apart.
- **Singular vectors are about as good as length.** They are directions in embedding space,
  so they likely encode the topic or form of the question rather than the cloud's shape.
- **The ED model's features are no better than the untrained model's.**
- **Centred and uncentred SVD give similar results.**
- **The best routing gains about +0.005 on seed 43,** a third of the ceiling. Gains measured
  on seed 42 are larger (+0.007 to +0.012) because the classifier partly learns that pair of
  models.

## Next steps

Plans are in [`../docs/next_steps.md`](../docs/next_steps.md). As of 2026-11-23:

1. **Faster encoding,** since it is 96% of the time: float16 autocast, two GPUs, tokenising
   once.
2. **FEVER in domain:** new models trained on FEVER, two seeds per method and both loss
   scales, after the encoding work.
3. **New models are trained on one GPU model,** or the card is treated as one more seed.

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
uv run python scripts/evaluate.py --dataset arguana --model models/ed-lr2e-05-s100 --sim ed --device cuda:1
uv run python scripts/by_query_length.py --dataset arguana --name seed42 \
    --ed-model models/ed-lr2e-05-s100 --cos-model models/cos-lr2e-05-s100
uv run python scripts/svd_features.py --model distilbert-base-uncased --device cuda:1
uv run python scripts/svd_features.py --model models/ed-lr2e-05-s100 --device cuda:1
uv run --group analysis python scripts/predict_winner.py
```

Other seeds, the 512-token limit and loss scale 20 use `--seed 43`, `--max-seq-len 512` (for
training and evaluation) and `--scale 20`.
