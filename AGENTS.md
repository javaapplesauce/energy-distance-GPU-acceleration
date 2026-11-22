# Agent guide

Orientation for coding agents working in this repository. Humans should start with
`README.md` and `results/SUMMARY.md`.

## What this project is

A GPU implementation of **energy distance** as a retrieval score, and a replication of the
HotpotQA experiments from Gokul Natesan's report. A query is kept as one vector per token; a
document is one mean-pooled vector. The score is the negated energy distance:

```
A[q,j] = mean over the query's tokens of ‖x_i − y_j‖      cross term
B[q]   = mean over token pairs of ‖x_i − x_k‖             query self term
score[q,j] = −(2·A[q,j] − B[q])                           higher = more similar
```

The baseline is cosine similarity between mean-pooled vectors. Both use
`distilbert-base-uncased` fine-tuned on HotpotQA.

## Commands

```bash
uv sync                                                    # Python 3.12, torch 2.10.0+cu128
uv run pytest                                              # 19 tests, a few seconds
uv run python scripts/make_subset.py tiny small report50k dev20 train_pairs   # downloads ~1 GB once
uv run python scripts/check_equivalence.py --subset tiny small                # CPU vs GPU
uv run python scripts/evaluate.py --subset report50k --model <dir> --sim ed --device cuda:1
```

The evaluation scripts default to `cuda:1` and `train.py` to `cuda:0`. On another machine
pass `--device` / `--gpu`. Set `CUDA_DEVICE_ORDER=PCI_BUS_ID` so indices match `nvidia-smi`.

## File map

### Top level

| File | What it does |
|---|---|
| `README.md` | Human overview: setup, run commands, table of samples |
| `AGENTS.md` | This file |
| `CLAUDE.md` | One line that imports this file for Claude Code |
| `pyproject.toml` | Dependencies. `torch` is pinned to 2.10.0 from the cu128 index |
| `uv.lock` | Locked versions; regenerate with `uv lock`, do not edit by hand |
| `.gitignore` | Ignores `.venv/`, `cache/`, `runs/`, `models/` |

### `src/edgpu/` (the library)

| File | What it does |
|---|---|
| `energy.py` | The math. `cross_term` is the GPU kernel (one matrix multiplication, in-place sqrt, masked mean). `query_self_term` computes B in float64. `energy_scores` combines them. `reference_scores` is the slow float64 answer key that loops over pairs. `pooled` and `cosine_scores` are the cosine baseline |
| `retrieve.py` | `retrieve` scores all queries against all documents: length-sorted query batches, document chunks sized from a memory budget, top-k merged on the device, optional stage timings. `retrieve_reference` does the same from the float64 formulas. `to_run` converts results to a `pytrec_eval` run |
| `encode.py` | `Encoder` runs the model: queries to a `QueryCloud` (token vectors stored without padding), documents to mean-pooled vectors. `QueryCloud.padded` builds padded batches with masks. `embed_subset` encodes a sample and caches it in `cache/emb/`. `model_tag` names result and cache files |
| `data.py` | Downloads BEIR HotpotQA from the Hugging Face Hub. `SPECS` defines the named samples. `draw_ids` picks query and document IDs, `build_subset` / `load_subset` materialise their text, `load_train_pairs` builds the 170,000 training pairs. Defines `ROOT` and `CACHE` |
| `metrics.py` | `evaluate`: NDCG, recall and MAP at k through `pytrec_eval`, rounded to 5 decimals like BEIR |
| `timing.py` | `timed` (wall clock with GPU synchronisation), `device_name`, `env_info` |
| `__init__.py` | Empty package marker |

### `scripts/` (entry points, each has a usage line in its docstring)

| File | What it does |
|---|---|
| `make_subset.py` | Builds the named samples and the training pairs |
| `check_equivalence.py` | Scores a sample four ways (float64 reference, CPU kernel, GPU kernel, GPU end to end) and passes only if every ranking difference is explained by float32 round-off. Writes `results/equivalence/` |
| `train.py` | Fine-tunes DistilBERT with in-batch negatives using `--sim ed` or `--sim cos`. Evaluates on `dev20` after each epoch, keeps the best epoch in `--out`, resumes from `--out/state.pt` |
| `evaluate.py` | One model, one sample, one similarity, one device. Writes `results/<subset>/<model tag>/` |
| `evaluate_full.py` | One model on the full test set (7,405 queries, 5.23M passages). Encodes in 250,000-passage parts saved under `cache/emb/`, so it resumes after an interruption; about 80 min per model on one GPU. Writes `results/full/<model tag>/`, including per-query NDCG@10 |
| `benchmark.py` | Times each stage for `cos`, `ed` (ours) and `ed-prior` (the prior work's scoring loop). Writes `results/benchmark/`. Run only when the GPUs and CPU are idle |
| `by_query_length.py` | NDCG@10 split by query length, ED-trained model against cosine-trained model. With `--subset full` it reads the per-query files `evaluate_full.py` saved |
| `log_to_wandb.py` | Uploads every trained model's settings, loss curve, dev and test metrics, plus summary tables, to the Weights & Biases dashboard. Run it again after new experiments; it replaces runs by name. Needs `uv run --group tracking` and a W&B login |

### `tests/`

| File | What it does |
|---|---|
| `test_energy.py` | Kernel equals the float64 reference and the prior implementation, on CPU and GPU; padding and token order do not matter; the self term does not change rankings; `retrieve` does not depend on batch or chunk size |
| `test_data.py` | Sampling rules, checked on a small fake corpus (no download) |
| `prior_impl.py` | The prior work's `ed_calc` and `energy_distance`, copied unchanged from `gnatesan/mteb-evaluator`. A test oracle: **do not edit** |

### `data/subsets/`

`tiny.ids.json`, `small.ids.json`, `report50k.ids.json`, `dev20.ids.json`: the query and
document IDs that define each sample. These are the source of truth; `build_subset` reads
them if present and only draws new IDs if a file is missing.

### `docs/`

| File | What it does |
|---|---|
| `prior_work.md` | Summary of the report, the numbers being replicated, how the prior code computes the score, open questions for its author |
| `gpu_plan.md` | What runs on the GPU and why, kernel design, precision choices, equivalence results, measured runtime, next steps |

### `results/`

| Path | What it holds |
|---|---|
| `SUMMARY.md` | Hand-written summary of every result; update it when numbers change |
| `equivalence/<subset>__<model tag>.json` | Output of `check_equivalence.py` |
| `report50k/<model tag>/<sim>_<device>.json` | Output of `evaluate.py` |
| `report50k/by_query_length__<name>.json`, `full/by_query_length__<name>.json` | Output of `by_query_length.py`, per seed and averaged over both seeds |
| `full/<model tag>/<sim>_cuda.json`, `<sim>_per_query_ndcg10.json` | Output of `evaluate_full.py` |
| `benchmark/<model tag>.{json,md}` | Output of `benchmark.py` |
| `training/<model>.json` | Per-epoch dev NDCG@10 from `train.py` |

### Not in the repository (git-ignored, created locally)

| Path | What it holds |
|---|---|
| `models/` | Trained weights. `models/ed-lr2e-05-s100` and `models/cos-lr2e-05-s100` are the two models behind the results; retraining takes about 1 h 45 min each |
| `cache/` | Materialised samples, training pairs, cached embeddings |
| `runs/` | Training logs |

## Rules for changing this code

- **Accuracy comes before speed.** Any change to encoding or scoring must pass
  `scripts/check_equivalence.py` on `tiny`, `small` and `report50k` before its timings count.
- **Scoring stays in float32.** A float16 matrix multiplication changed top-10 lists in a
  synthetic test. The query self term stays in float64 with a zeroed diagonal.
- **The query self term never changes a ranking** with single-vector documents. Do not spend
  effort accelerating it; `train.py` leaves it out of the loss for the same reason.
- **Queries include `[CLS]` and `[SEP]` and nothing is L2-normalised** for energy distance,
  to match the prior work.
- **Do not regenerate the sample ID files.** Results are only comparable on the same IDs.
- **Say which token limit a number uses.** Results exist at 128 tokens (the scripts' default,
  two seeds) and at 512 tokens (`--max-seq-len 512`, the setting that matches the report).
- **Model tags include the weight file's modification time,** so result and cache file
  names change when a model is retrained.
- **Report numbers with their source.** The targets from the report and the measured values
  are in `docs/prior_work.md` and `results/SUMMARY.md`.
