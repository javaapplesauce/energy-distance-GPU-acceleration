# energy-distance-GPU-acceleration

GPU implementation of energy distance as a retrieval score, replicating the HotpotQA
experiments from Gokul Natesan's report *Energy Distance Investigation to Improve
Computational Cost of LLMs*.

A question is kept as a cloud of token vectors and each document as one vector. The score is
the negated energy distance between the two, compared against plain cosine similarity.

`--sim ed-cloud` keeps each document as a cloud of token vectors as well, so the score is the
energy distance between two clouds. Trained this way (two seeds), it scores NDCG@10 0.821 and
0.819 on the 50,000-passage subset, about 0.015 above both earlier methods; the full corpus is
not measured yet. See [`results/SUMMARY.md`](../results/SUMMARY.md), section 9, and
[`docs/gpu_plan.md`](../docs/gpu_plan.md), section 7.

- [`results/SUMMARY.md`](../results/SUMMARY.md): all results. Start here.
- [`docs/gpu_plan.md`](../docs/gpu_plan.md): what is computed on the GPU and why.
- [`docs/prior_work.md`](../docs/prior_work.md): what the report did and the numbers we replicate.
- [`docs/next_steps.md`](../docs/next_steps.md): plans for more datasets, faster encoding and
  other distances.
- [`AGENTS.md`](../AGENTS.md): what every file does, and the rules for changing the code.
- [W&B dashboard](https://forge.coreweave.com/wandb/rjl2194-columbia-university/energy-distance-gpu):
  one run per trained model.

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

# 4. Evaluate on the report's 50,000-passage subset, then on the full 5.23M-passage corpus
#    (the full corpus takes about 80 min of encoding per model and resumes if interrupted)
uv run python scripts/evaluate.py --subset report50k --model models/ed-lr2e-05-s100 --sim ed --device cuda:1
uv run python scripts/evaluate.py --subset full      --model models/ed-lr2e-05-s100 --sim ed --device cuda:0
#    The same model on another BEIR dataset's test set, without retraining
uv run python scripts/evaluate.py --dataset arguana  --model models/ed-lr2e-05-s100 --sim ed --device cuda:1

#    Documents as clouds too: train with that loss, then check and evaluate on the 50,000-passage subset
uv run python scripts/train.py --sim ed-cloud --scale 100 --device cuda:0 --out models/edcloud-lr2e-05-s100
uv run python scripts/check_equivalence.py --subset tiny small --sims ed-cloud --model models/edcloud-lr2e-05-s100
uv run python scripts/evaluate.py --subset report50k --model models/edcloud-lr2e-05-s100 --sim ed-cloud --device cuda:1

# 5. Time every stage (run with idle GPUs)
uv run python scripts/benchmark.py --model models/ed-lr2e-05-s100 --methods ed ed-prior

# 6. Upload the runs to the W&B dashboard (needs `wandb login`)
uv run --group tracking python scripts/log_to_wandb.py --entity rjl2194-columbia-university
```

## Samples

| Name | Queries | Documents | Purpose |
|---|---|---|---|
| `tiny` | 50 test queries | their 100 gold passages | first CPU-vs-GPU check |
| `small` | same 50 | 1,000 (gold + distractors) | same check with distractors |
| `report50k` | all 7,405 test queries | 50,000 | the report's test subset |
| `dev20` | 1,089 dev queries | their 2,155 gold passages | model selection during training |
| `full` | all 7,405 test queries | all 5,233,329 | the whole test set |

### Experimental fused document-cloud scoring

The optional `numba` backend fuses post-matmul distance conversion and masked means;
PyTorch remains the default. All 40 targeted kernel/retrieval tests passed on a Colab T4.
Public base-DistilBERT smoke checks preserved top-10 rankings on all 50 tiny/small queries.
Synthetic and public-model measurements are **exploratory**, not final trained-model speed claims.

- [Implementation and validation plan](../docs/fused_cloud_plan.md)
- [Reproducible Colab notebook](../notebooks/Fused_ED_Experiments.ipynb)
- [Observed experiment summaries and figure](../results/fused/exploratory/README.md)
- [Draft report section](../docs/drafts/fused_extension_report.md) and [slide content](../docs/drafts/fused_extension_slides.md)

Use `uv sync --group fused --group dev` for the tested CUDA dependency versions.
The released trained checkpoint passes full tiny/small FP64 checks; [trained results and settings](../results/fused/trained_t4_20261215/README.md) include six-run timing samples. On report50k, both GPU backends completed quality evaluation with NDCG@10 **0.82076** and identical per-query NDCG@10 for all 7,405 queries. [Recovered quality files](../results/fused/report50k_durable_20261215/quality/) and the [submission evidence summary](../results/fused/submission_evidence_20261216.json) are committed.

**Report50k numerical validation is incomplete, and its dependent repeated timing benchmark did not complete.** Colab disconnected during validation and subsequently refused GPU access because of usage limits. Equal quality metrics do not prove equal scores or rankings. Small and synthetic timing findings remain preliminary, and no qualified report50k speedup is claimed. Optional `--mmap-doc-clouds` uses file-backed FP32 document storage for limited host RAM.

For the restart, use the [persistent report50k workflow](../docs/report50k_durable_restart.md). Completed phases are snapshotted to verified Google Drive storage; paired timing samples are checkpointed outside measured intervals.
