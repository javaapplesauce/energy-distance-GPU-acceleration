# Results summary

Energy distance (ED) against cosine similarity for retrieval on HotpotQA, and CPU against GPU
for computing it. Run from 2026-11-14 to 2026-12-03 on one workstation: Intel i9-10920X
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
9. **Which questions ED wins is partly predictable, but not from any single vector
   component.** At loss scale 100, a classifier fitted on the test questions' vectors
   predicts the winner on 4,358 dev questions it never saw with AUC 0.595 (0.5 is chance;
   the same classifier scores at most 0.52 against labels with no method difference and 0.53
   against shuffled ones). ED does better on questions with more proper nouns, capitalised
   words and rare word pieces; cosine on questions with more ordinary nouns, articles and
   dates. Plain properties of the question predict almost as well (0.581) and account for
   most of what the classifier knows; read token by token, its direction lines up with
   people's names (section 8).
10. **Keeping documents as token clouds helps ED on the 50,000-passage subset.** Trained with
   the energy distance between the question's tokens and the passage's tokens, instead of the
   passage's average vector, the model scores NDCG@10 0.821 and 0.819 (seeds 42 and 43),
   ahead of the ED model with the same seed by 0.016 and 0.012 and of the cosine model by 0.015
   in both seeds, in every question-length group. Scoring costs about 75 times as long, and
   the full corpus is not measured yet (section 9).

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
| `report50k` | untrained | differ by at most 0.00003 | 7,402/7,405 (cosine), 7,401/7,405 (ED) | 1e-5 (ED), 7e-7 (cosine) |
| `tiny`, `small` | untrained, ED with document clouds (`ed-cloud`) | identical | 50/50 identical | 9e-6 |
| `report50k` | untrained, `ed-cloud` | identical | 7,397/7,405 identical, 8 near-ties | 1e-5 |

"Identical" means equal to five decimals. A near-tie is a pair of passages whose exact scores
are closer together than float32 round-off, so two processors that add in a different order
can rank them either way. Every differing list was checked in float64 and none had another
cause. On `report50k` the float64 reference ran on 20 sampled queries; the CPU and GPU kernels
were compared on all 7,405. The kernel also matches the prior work's own `energy_distance`
function to 1e-4 in a unit test. The untrained rows were rerun on 2026-12-06 with `ed-cloud`
added and real CPU encoding, so they replace an earlier run in which both paths had used the same
vectors (`results/equivalence/*__distilbert-base-uncased.json`).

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

## 8. Which vector components separate ED winners from cosine winners

The advisor's question: z-transform every query's token matrix (each of the 768 columns,
over all tokens of all questions, gets mean 0 and standard deviation 1), find which columns
differ between questions that ED wins and questions that cosine wins, and say in words what
those columns respond to. The plan, its controls and what changed are in
[`../docs/next_steps.md`](../docs/next_steps.md) section 4. All numbers below are for the
untrained DistilBERT encoder as the shared coordinate system, 128 tokens for the features,
loss scale 100, the full 5.23M-passage corpus and NDCG@10, unless a line says otherwise.
Files are under `results/components/`.

**In plain language.** For each question we know which model ranked its two correct passages
higher. That label is mostly luck: two cosine models that differ only in their random seed
"win" on nearly as many questions as an ED model and a cosine model do. So the analysis pools
four matched pairs of models, runs the methods a second time on labels where no method
difference can exist, chooses everything on the 7,405 test questions, and then checks it once
on 4,358 dev questions whose outcomes had not been used. What survived that check is a
classifier and a pattern spread over many columns, not a handful of columns. The properties
confirmed on the dev questions say ED tends to win on questions with more proper nouns,
capitalised words and rare word pieces, and cosine on questions with more ordinary nouns,
articles and dates. Read token by token, the direction the classifier uses lines up with
people's names, especially rare names the tokenizer splits into pieces (`Wang Xiao|shu|ai`);
that reading is an interpretation, not part of the pre-set test. Simple counts over the
question's words predict the winner almost as well as the 768 columns.

### Winners and how repeatable they are (stage 0)

`labels__scale100.json`, `labels__scale20.json`, `labels__fever.json`.

| | First model wins | Second model wins | Tie |
|---|---|---|---|
| One matched pair at scale 100 (ED, cosine; four pairs) | 29.1 to 29.7% | 28.1 to 29.7% | 40.9 to 42.8% |
| Two models of one method (five pairs) | 26.7 to 29.3% | 24.8 to 27.9% | 45.3 to 46.5% |
| Pooled over the four matched pairs (sign of the mean difference) | 3,007 | 2,924 | 1,474 |
| Consistent: one method wins in at least 3 of 4 pairs and never loses | 680 | 666 | |

- Two matched pairs name the same winner for 60.4% of the questions neither ties (57.5 to
  61.3% per pair of pairs); two same-method pairs for 47.6 to 52.5%. ED wins in all four pairs
  on 340 questions and cosine on 325, where 55 and 51 would be expected by chance. So a
  repeatable preference exists, but one pair's label agrees with it at most about 73% of the
  time.
- Question length alone does not separate the groups at scale 100 (AUC 0.508 for the token
  count); at scale 20 it does (0.598).
- On FEVER (out of domain, 128 tokens) cosine wins on 29 to 32% of the 6,666 questions and ED
  on 17 to 18%.

### Selection and confirmation (stages 2 and 3)

Each question has 3,840 features: 5 summaries (mean, standard deviation, maximum, minimum,
share of tokens beyond ±2) of each of the 768 z-scored columns. Three families of methods
were run on the pooled label and on labels with no method difference: one column at a time
(Welch, Mann-Whitney, mutual information, false discovery rate 5%; all 10 such labels),
stability selection of sparse logistic regression and boosted trees with a label-shuffle
threshold (6 of them). Everything was then frozen (`frozen__scale100__base.json`, frozen at
18:35 on 2026-12-03) and evaluated once on the dev questions
(`confirmation__scale100__base.json`, 18:39). Of the 4,358 dev questions, 3,435 have a winner.

| | Test (discovery, cross-validated) | Dev (one confirmation, frozen classifier) |
|---|---|---|
| Classifier on all 3,840 features, pooled label, AUC | 0.586 | **0.595** (0.577 to 0.614) |
| Same classifier, one matched pair's label | 0.533 to 0.591 | 0.570 to 0.595 |
| Same classifier, consistent winners only | 0.664 | 0.684 |
| Pooled labels with no method difference (seed 42 against 43, and two sign-flipped combinations) | 0.513 to 0.517 (each label's own classifier) | 0.492 to 0.518 (frozen classifier) |
| Shuffled labels, largest of 20 (test) and 200 (dev) | 0.521 | 0.530 |
| Classifier on 38 plain properties of the question | 0.579 | **0.581** (0.562 to 0.600) |
| Classifier on the 3,840 features with the 38 properties regressed out | 0.530 | |
| Token count alone | 0.507 | |
| Singular values of each question's token matrix (the first suggestion) | 0.555 | |
| Correlation of the 3,840 differences between test and dev | | **0.611** (shuffled labels: 95th percentile 0.188) |

Sources: `selection__scale100__base.json` (test) and `confirmation__scale100__base.json` (dev).
Section 7 tests the advisor's first suggestion, the singular values and vectors of each query,
in full on single-pair labels; the singular-value row here is a smaller check with the pooled label.

- **Confirmed by the pre-set rule:** the classifier (interval above 0.5), the pattern of
  differences, the property classifier, and 8 of the 10 pre-listed properties (table below).
- **Checks added after the confirmation** (`controls__scale100__base.json`; not part of the
  pre-set test) indicate that the classifier is about the method, not about two training runs
  disagreeing: on dev it stays at 0.478 to 0.519 for all 12 labels with no method difference,
  it predicts ED models against cosine models they were never paired with (0.547 to 0.597,
  including the cosine model trained on the TITAN V), and each model's NDCG@10 relative to the
  average of all models correlates with the classifier's score at +0.06 to +0.12 for all four
  ED models and −0.03 to −0.10 for all five cosine models. Two cautions from the verification:
  a classifier fitted to a no-difference label on test reaches up to 0.545 on dev, and such a
  label's own pattern replicates on dev at up to 0.41, so 0.41, not 0.188, is the like-for-like
  bar for the pattern (independent checks, not in a result file).
- **No single column is a finding on its own.** Two features passed the four pre-set
  conditions on test (two families select it, same sign in every pair, no null label selects
  it, survives regressing out the token count): the mean of column 179 (d = 0.147) and of
  column 545 (0.178). Both kept their sign on dev (0.066 and 0.130, Holm p 0.027 and 0.00015).
  But labels with no method difference give column 179 a dev difference as large or larger
  (same-method labels up to 0.106, the sign-flipped combination 0.134); column 545 also passes
  the pre-set test on the seed-42-against-43 label (d 0.078, Holm p 0.022) and falls to 0.027
  once the 38 plain properties are regressed out (`controls__scale100__base.json`). With the ED
  models' own vectors instead of untrained DistilBERT, the conditions pick a different column
  (58; `selection__scale100__ed.json`).
- The plain properties account for most, not all, of what the columns know: with them
  regressed out, the columns still reach 0.530 on test, and on dev the frozen classifier's
  score keeps AUC 0.542 (0.523 to 0.561) beyond the properties (independent check).
- The trees select no single feature (held-out AUC 0.569 on test) and sparse selection picks
  3, so the signal is spread over many columns, as the pilot suggested: 431 of 3,840 features
  pass the one-column tests on test, and the largest standardised difference is 0.18.
- About a quarter of the dev questions share a correct passage or similar wording with a test
  question. Without them the dev AUC is 0.591 (independent check). The rarity properties count
  word pieces over all questions, dev text included (no dev outcomes).

### What the pattern is (stage 4)

Plain properties of the question, AUC for "ED wins" on test and dev (0.5 = no relation; above
0.5 = more of it in ED winners). Pre-listed means chosen on test, same sign in all four pairs
and no label without a method difference picked it; only those were tested by the pre-set rule
(`frozen__scale100__base.json`, `confirmation__scale100__base.json`).

| Property of the question | Test | Dev | Pre-set test |
|---|---|---|---|
| Share of proper nouns | 0.539 | 0.541 | confirmed |
| Mean rarity of the word pieces | 0.534 | 0.543 | confirmed |
| Share of capitalised pieces | 0.537 | 0.537 | confirmed |
| Share of pieces inside a named entity | 0.519 | 0.522 | confirmed, narrowly (lower end 0.502) |
| Rarest word piece | 0.509 | 0.522 | confirmed, narrowly (lower end 0.504) |
| Share of nouns | 0.470 | 0.477 | confirmed |
| Share of determiners | 0.461 | 0.467 | confirmed |
| Number of DATE entities | 0.486 | 0.478 | confirmed |
| Share of function words | 0.481 | 0.483 | not confirmed (interval reaches 0.501) |
| Number of ORG entities | 0.478 | 0.498 | not confirmed |
| Pieces continuing a split word (`##shu`) | 0.550 | 0.563 | not tested: two no-difference labels picked it on test |
| Word pieces per word | 0.552 | 0.552 | not tested: one no-difference label picked it |
| Number of PERSON entities | 0.547 | 0.551 | not tested: three no-difference labels picked it, including seed 42 against 43 |

The classifier's weights on the 768 column means form one direction in the token space. Over
2.15 million tokens of the 96,763 test, held-out dev and training questions, without [CLS]
and [SEP] (`meaning__scale100__base.json`; card
`cards/distilbert-base-uncased__classifier-direction-no-special.md`):

- Its value separates tokens inside a person's name from other tokens with AUC 0.893, and
  pieces that continue a split word with 0.833. Its best one-rule description, chosen on half
  the questions and tested on the other half, is "part of a person's name and a rare word
  piece" (AUC 0.907); that rule explains 21% of the direction's variance. These token-level
  AUCs say how closely the direction lines up with names, not how much ED gains.
- None of 200 random directions is as name-sensitive. Directions fitted the same way to the
  null labels reach at most 0.20 on |AUC − 0.5| for names, and random directions shaped like
  the data up to 0.38, against 0.39 for the real direction (independent check). How strong its
  best rule looks depends on the reference: 3% of plain random directions match it, 18 to 37%
  of data-shaped ones.
- Its highest tokens are pieces of rare personal names, many Chinese (`Wang Xiao|shu|ai`,
  `Zhang Yi|mou`, `Chen Kai|ge`); its lowest are "the" before an event or a year, and words
  such as "tournament", "tennis", "Open", "World War" and "Miss".
- At the level of whole questions the difference is modest: on the test questions ED winners
  have 13.9% PERSON pieces against 10.8% for cosine winners (some labels without a method
  difference lean the same way, AUC 0.521 to 0.530 against 0.548), and on dev, names and split
  words explain about a third of the classifier's lead over chance (independent check).
- Columns 179 and 545 on their own have no specific meaning by the pre-set test: 179's best
  description is weak, and 545's ("punctuation at the end", the question mark) is matched or
  beaten by 13% of all columns.

### Which part of ED is responsible (stage 5)

Every model scored three ways: ED, distance from the mean token vector ("centre"), and cosine
(`decomposition__scale100.json`, `decomposition__scale20.json`, and `-dev` for the dev
questions; the dev decomposition was added after the confirmation).

| Contrast | Test, 12 models | Dev, 12 models |
|---|---|---|
| Distance instead of angle (centre − cosine) | +0.004 to +0.010, all intervals above zero | +0.003 to +0.008, 11 of 12 intervals above zero |
| All tokens instead of their centre (ED − centre), ED-trained at scale 100 (128 s42, 128 s43, 512 s42, 512 s43) | −0.001, +0.006, +0.005, +0.012 | +0.000, +0.008, +0.005, +0.010 |
| The same, cosine-trained at scale 100 | −0.001 to −0.003 | −0.003 to +0.000 |
| The same, both methods at scale 20 | +0.000 to +0.004 | +0.003 to +0.005 |
| Trained weights, ED-trained minus cosine-trained, pooled pairs, scored with cosine / with ED: scale 100 | −0.007 / −0.001 | −0.002 / +0.003 |
| The same at scale 20 | −0.024 / −0.025 | −0.027 / −0.027 |

- **Scoring by distance helps every model, including the cosine-trained ones.** A cosine model
  scored with ED or with distance from its centre beats the same model scored with cosine in
  all six cosine-trained models, on test and on dev (`results/components/full*/`).
- Using all tokens rather than their centre helps mainly the ED-trained models at scale 100;
  at scale 20 it helps both methods.
- ED-trained weights are not better on their own: at scale 100 they tie the cosine-trained
  weights under ED scoring (−0.001 and +0.003, two seeds, well inside the seed-to-seed spread)
  and trail under cosine scoring; at scale 20 they trail clearly.
- On the 50,000-passage subset, with the margin to the best wrong passage as outcome, removing
  columns 179 and 545 changes the ED models' decisions more than removing random columns of the
  same spread (share of random sets at least as large 0.005 to 0.033), and not the cosine models'
  (0.79 to 0.93). Against random columns not matched on spread the share is 0.34 to 0.56, and
  per-column differences between ED and cosine winners, with each question's margin fitted
  out, stay within the range of the null labels. Test questions only, descriptive
  (`ablation__*.json`).

### Other settings (stage 6) and robustness

- **Loss scale 20** (two matched pairs, 512 tokens; `confirmation__scale20__base.json`): frozen
  and confirmed on dev like scale 100. Classifier AUC 0.644 (0.625 to 0.663), pattern correlation
  0.870, plain properties 0.659. The pattern differs from scale 100: ED wins on longer questions
  (words, AUC 0.634 on dev) with a smaller share of capitalised pieces (0.389) and of pieces
  inside named entities (0.454), both confirmed; the PERSON count (0.467) was not pre-listed.
  With the plain properties regressed out the columns reach 0.50 to 0.53 on test. The 3 reported
  features (means of columns 237 and 251, maximum of 584) confirm on dev (d 0.239, −0.262, 0.172)
  but fall to 0.00 to 0.06 in size once the properties are regressed out
  (`controls__scale20__base.json`). The verification agents did not attack the scale-20 results.
- **FEVER** (out of domain, the two 128-token pairs, test questions only; `selection__fever__base.json`):
  not interpretable, because the controls fail. Labels with no method difference are nearly as
  predictable as the real one (cross-validated AUC 0.749 and 0.724 against 0.791), and the
  one-column tests select 1,074 to 1,549 features for them against 1,919 for the real label.
  Likely causes, not tested: out of domain the two seeds' models differ strongly in which claims
  they get right, and many FEVER claims share an entity and its evidence, which cross-validation
  splits across folds.
- **Robustness** (the ED and cosine models' own vectors instead of untrained DistilBERT,
  without [CLS] and [SEP], 64 principal axes instead of columns; test questions only):
  Untrained DistilBERT without [CLS] and [SEP] selects the same two columns
  (179 and 545) and predicts at 0.587. The ED models' own vectors (averaged over the four ED
  models) and the cosine models' own vectors predict at 0.580 and 0.579 but select other
  columns: the standard deviation and minimum of column 58 for the ED models; the standard
  deviation of 308, the minimum of 58 and the tail share of 720 for the cosine models. 64
  principal axes of the untrained vectors predict at 0.573 and select 5 axes. In every case the
  columns fall to 0.518 to 0.531 once the plain properties are regressed out, and the two pooled
  labels with no method difference stay at 0.508 to 0.524. These runs used the lighter setting
  (sparse selection and trees only on the real label and two pooled nulls;
  `selection__scale100__{ed,cos}.json`, `selection__scale100__base__{no-special,pca64}.json`).
- **The tuned models of the temperature sweep** were not analysed: they do not exist yet. The
  scripts take a list of matched pairs, so the analysis can be rerun on them.

### Assumptions

These are the plan's defaults for four questions not yet answered by the mentors:
untrained DistilBERT as the shared "query matrix" (the ED and cosine models' own vectors are
run as robustness checks); winners by NDCG@10 with ties left out (a rank-based outcome that
breaks ties names the same winner for 83% of the non-tied questions, `labels__scale100.json`);
z-statistics pooled over all tokens, so long questions weigh more (equal weight per question
gives nearly the same one-column results, 444 features against 431,
`selection__scale100__base__per-question.json`); loss scale 100 first, scale 20 as a second
setting.

## 9. Documents as clouds (`ed-cloud`)

Elton's variant (branch `ed-cloud-docs`, merged 2026-12-06): the passage is kept as a cloud of
token vectors too, and the score is the energy distance between the two clouds,
−(2A − B − C), where C is the mean distance between two tokens of the passage. The formulas
and the kernel are in [`../docs/gpu_plan.md`](../docs/gpu_plan.md) section 7. Two models were
trained with this score on the TITAN V, like the ED models they are compared with (loss scale
100, 128 tokens, 10 epochs, seeds 42 and 43), and evaluated on the 50,000-passage subset; the
full corpus needs a two-stage scorer that is not built (over 1 TB of passage vectors).

**In plain language.** So far a passage was squeezed into its average vector before being
compared with the question's tokens. Here every token of the passage takes part, and the
score rewards a passage whose tokens cover the question's tokens. With the model trained this
way, the right passages come out on top more often than with either earlier method, in both
seeds, by about 0.015 NDCG@10, roughly six times the seed-to-seed spread on this subset.

NDCG@10 on the 50,000-passage subset, each model scored the way it was trained
(`results/report50k/<model>/<sim>_cuda.json`):

| | Seed 42 | Seed 43 |
|---|---|---|
| ED with document clouds (`edcloud-lr2e-05-s100`) | **0.82076** | **0.81889** |
| ED, pooled documents (`ed-lr2e-05-s100`) | 0.80460 | 0.80707 |
| Cosine (`cos-lr2e-05-s100`) | 0.80537 | 0.80391 |

Paired over the 7,405 questions, with 95% intervals over questions
(`results/report50k/by_query_length__edcloud-vs-*.json`):

| | Seed 42 | Seed 43 | Seeds averaged |
|---|---|---|---|
| Document clouds − ED | +0.0162 (+0.013 to +0.020) | +0.0118 (+0.009 to +0.015) | +0.0140 (+0.012 to +0.016) |
| Document clouds − cosine | +0.0154 (+0.012 to +0.019) | +0.0150 (+0.011 to +0.019) | +0.0152 (+0.012 to +0.018) |

- **The gain is in both matched pairs and in every length group** (under 13 words, 13 to 20,
  over 20) against both methods. Two seeds of one method differ by 0.0025 (ED) and 0.0015
  (cosine) here, so the gap is well outside seed noise on this subset. On the full corpus seed
  spread was larger (up to 0.016), which is why the full-corpus number is still needed.
- **It is mostly at the top of the list:** NDCG@1 0.881 and 0.880 against 0.865 and 0.867 (ED)
  and 0.865 and 0.863 (cosine); Recall@100 0.952 against 0.950.
- **The development set used to pick the epoch does not separate the methods** (best dev
  NDCG@10 0.935 and 0.933, against 0.936 and 0.934 for ED; `results/training/edcloud-*.json`).
  It contains only the relevant passages, so it is an easy ranking task for every method.
- **A model has to be trained with this score.** Scored with document clouds, the existing ED
  models fall to 0.639 and 0.668 and the cosine models to 0.786 and 0.784; the new models
  scored with pooled documents fall to 0.736 and 0.725 (ED) and 0.755 and 0.747 (cosine).
- **Accuracy check:** CPU, GPU and a float64 reference agree on `tiny`, `small` and `report50k`
  (8 near-ties on 7,405 questions, all within float32 round-off; section 4).
- **Cost:** the subset has 3.67 million passage tokens (73 per passage), so the passage
  vectors take about 11 GB in host memory instead of 0.15 GB. Scoring 7,405 questions takes
  130 s on the TITAN V and 133 s on a 2080 Ti, against 1.7 and 1.8 s for ED with pooled
  passages (about 75 times as long; peak GPU memory 2.4 GB for both; encoding the passages as
  clouds takes 37 s; `results/benchmark/edcloud-lr2e-05-s100.json`, 3 repeats each). Training
  takes about the same time as ED (11 to 14 min per epoch against 10).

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

# Winner classifier from the SVD of each query (section 7); needs `uv sync --group analysis`
uv run python scripts/svd_features.py --model distilbert-base-uncased --device cuda:1
uv run python scripts/svd_features.py --model models/ed-lr2e-05-s100 --device cuda:1
uv run --group analysis python scripts/predict_winner.py

# Component analysis (section 8); needs `uv sync --group analysis`
uv run python scripts/evaluate.py --subset full --queries dev --model models/ed-lr2e-05-s100 \
    --sim ed centre cos --ranks --out-root results/components --device cuda:0   # each model, test and dev
uv run python scripts/encode_queries.py --model distilbert-base-uncased --queries test dev train
uv run python scripts/winner_labels.py --scale 100
uv run --group analysis python scripts/component_selection.py --setting scale100 --freeze
uv run --group analysis python scripts/component_confirmation.py --name scale100__base
uv run --group analysis python scripts/component_controls.py --name scale100__base
uv run --group analysis python scripts/component_interpretation.py --all-columns --no-special
uv run --group analysis python scripts/component_meaning.py --name scale100__base
uv run python scripts/component_ablation.py --part ablate split decompose --device cuda:1

# Documents as clouds (section 9)
uv run python scripts/train.py --sim ed-cloud --scale 100 --device cuda:0 --out models/edcloud-lr2e-05-s100
uv run python scripts/evaluate.py --subset report50k --model models/edcloud-lr2e-05-s100 --sim ed-cloud ed cos --device cuda:0
uv run python scripts/check_equivalence.py --subset tiny small report50k --sims cos ed ed-cloud
uv run python scripts/by_query_length.py --subset report50k --name edcloud-vs-ed-seed42 --ed-sim ed-cloud \
    --ed-model models/edcloud-lr2e-05-s100 --cos-model models/ed-lr2e-05-s100 --cos-sim ed
```

Other seeds, the 512-token limit and loss scale 20 use `--seed 43`, `--max-seq-len 512` (for
training and evaluation) and `--scale 20`.

## 10. Exploratory fused document-cloud scorer (Soaiba, December 14, 2026)

A separate optional Numba backend fuses post-GEMM distance conversion and both masked
means; the existing FP32 matmul, FP64 self terms and top-k remain. All 40 targeted
kernel/retrieval tests passed on a Colab T4. Synthetic and public base-DistilBERT
experiments are exploratory: trained-checkpoint/report50k validation is still pending.

For [settings, observed summaries, limitations and the figure](fused/exploratory/README.md):
long synthetic full cross term improves 1.35x, while small isolated operations slow down.
Alternating-order public base-model small retrieval has medians 758.84 / 722.93 ms
(PyTorch / fused), with identical top-10 results on 50/50 queries and NDCG@10 0.67276
for both. These are not a replication of the fine-tuned model's results. Raw traces
remain in Colab awaiting manual export; the committed files identify their provenance.

### Trained checkpoint continuation (December 15)

The primary released checkpoint passes the full literal FP64 reference on all 50
queries and documents in tiny/small: 50/50 top-10 matches each, zero genuine
mismatches, NDCG@10 0.98674 / 0.96547 across CPU and fused GPU. Shared GPU encoding
is used to isolate scoring. A six-run alternating-order confirmation on a T4
records small medians 752.11 / 712.84 ms (PyTorch / fused); report50k remains pending,
so timing claims are provisional. File-backed FP32 cloud storage and bounded
FP64 reference memory pass targeted tests (43 passed on the fresh T4).
[Evidence, settings and remaining work](fused/trained_t4_20261215/README.md).

### Completed quality and incomplete large-scale validation (December 16)

The optional PyTorch and fused GPU backends both completed report50k quality evaluation
on the trained seed-42 cloud checkpoint: NDCG@10 **0.82076**, Recall@10 **0.85618** and
Recall@100 **0.95165**. All 15 reported aggregate metrics and all 7,405 per-query
NDCG@10 entries match. [Recovered raw quality files](fused/report50k_durable_20261215/quality/)
and the [evidence summary](fused/submission_evidence_20261216.json) record the result.
Each backend has one quality pass on a T4, driver 580.82.07, torch 2.10.0+cu128 /
CUDA 12.8, FP32 scoring/FP64 self terms, 128 tokens, batch 128, 4 GB chunks and k=1000.
These passes have no repeated warmup/timing protocol, so their times are excluded from
speedup claims. Equal quality metrics do not establish equal score tables or rankings.

The report50k CPU/GPU/FP64 gate is **incomplete**. After an earlier signal-9 interruption
and a later one-hour timeout, a restart with no validation deadline reached a saved
heartbeat of 8,167 seconds. Colab subsequently disconnected and refused GPU access
because of usage limits. No completed numerical report is available, and the dependent
balanced repeated benchmark did not complete. Small/synthetic timing remains preliminary,
with no qualified report50k speedup, throughput or comparative memory result. The
[updated extension report](../docs/drafts/fused_extension_report.md) explains the limits.
