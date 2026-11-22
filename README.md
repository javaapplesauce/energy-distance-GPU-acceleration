# energy-distance-GPU-acceleration

GPU implementation of energy distance as a retrieval score, replicating the HotpotQA
experiments from Gokul Natesan's report *Energy Distance Investigation to Improve
Computational Cost of LLMs*.

A question is kept as a cloud of token vectors and each document as one vector. The score is
the negated energy distance between the two, compared against plain cosine similarity.

- [`docs/prior_work.md`](docs/prior_work.md): what the report did and the numbers we replicate.
- [`docs/gpu_plan.md`](docs/gpu_plan.md): what is computed on the GPU and why.
- [`results/SUMMARY.md`](results/SUMMARY.md): accuracy and runtime tables.

## Setup

Needs [`uv`](https://docs.astral.sh/uv/) and an NVIDIA GPU. `uv sync` creates `.venv` with
Python 3.12 and `torch 2.10.0+cu128`.

```bash
uv sync
uv run pytest                      # kernel = float64 reference = prior implementation
```

## Run

```bash
# 1. Download HotpotQA and draw the samples (ID lists are in data/subsets/)
uv run python scripts/make_subset.py tiny small report50k dev20 train_pairs

# 2. Do CPU and GPU give the same rankings?
uv run python scripts/check_equivalence.py --subset tiny small

# 3. Train the two models (about 1 h 45 min each on a 2080 Ti / TITAN V)
uv run python scripts/train.py --sim ed  --scale 100 --device cuda:0 --out models/ed-lr2e-05-s100
uv run python scripts/train.py --sim cos --scale 100 --device cuda:1 --out models/cos-lr2e-05-s100

# 4. Evaluate on the report's 50,000-passage test subset
uv run python scripts/evaluate.py --subset report50k --model models/ed-lr2e-05-s100  --sim ed  --device cuda:1
uv run python scripts/evaluate.py --subset report50k --model models/cos-lr2e-05-s100 --sim cos --device cuda:1

# 5. Time every stage (run with idle GPUs)
uv run python scripts/benchmark.py --model models/ed-lr2e-05-s100 --methods ed ed-prior

# 6. Evaluate on the full 5.23M-passage corpus (about 80 min per model, resumable)
uv run python scripts/evaluate_full.py --model models/ed-lr2e-05-s100 --sim ed --device cuda:0

# 7. Upload the runs to the Weights & Biases dashboard (needs `wandb login`)
uv run --group tracking python scripts/log_to_wandb.py --entity rjl2194-columbia-university
```

Dashboard: <https://forge.coreweave.com/wandb/rjl2194-columbia-university/energy-distance-gpu>
(Weights & Biases).

## Samples

| Name | Queries | Documents | Purpose |
|---|---|---|---|
| `tiny` | 50 test queries | their 100 gold passages | first CPU-vs-GPU check |
| `small` | same 50 | 1,000 (gold + distractors) | same check with distractors |
| `report50k` | all 7,405 test queries | 50,000 | the report's test subset |
| `dev20` | 1,089 dev queries | their 2,155 gold passages | model selection during training |

## Layout

```
src/edgpu/energy.py     the kernel, the float64 reference, cosine
src/edgpu/retrieve.py   batching, chunking, streaming top-k
src/edgpu/encode.py     query token clouds and pooled document vectors
src/edgpu/data.py       HotpotQA loading and sampling
src/edgpu/metrics.py    NDCG / recall through pytrec_eval
tests/prior_impl.py     the prior work's energy_distance, unchanged, as a test oracle
```
