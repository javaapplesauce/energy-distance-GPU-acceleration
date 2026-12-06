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

A second variant, `--sim ed-cloud`, keeps the document as a cloud of token vectors too
(distribution against distribution). The score gains a document self term:

```
A[q,j] = mean over query tokens and document tokens of ‖x_i − y_l‖
C[j]   = mean over pairs of document j's tokens of ‖y_l − y_m‖    document self term
score[q,j] = −(2·A[q,j] − B[q] − C[j])
```

The code is built and tested; no model has been trained or evaluated with it yet.

## Commands

```bash
uv sync                                                    # Python 3.12, torch 2.10.0+cu128
uv run pytest                                              # 30 tests, a few seconds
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
| `pyproject.toml` | Dependencies. `torch` is pinned to 2.10.0 from the cu128 index; `wandb` is in the optional `tracking` group |
| `uv.lock` | Locked versions; regenerate with `uv lock`, do not edit by hand |
| `.gitignore` | Ignores `.venv/`, `cache/`, `runs/`, `models/`, `wandb/` |

### `src/edgpu/` (the library)

| File | What it does |
|---|---|
| `energy.py` | The math. `cross_term` is the GPU kernel (one matrix multiplication, in-place sqrt, masked mean). `self_term` (alias `query_self_term`) computes B, or C for document clouds, in float64. `energy_scores` combines them. `cross_term_clouds` and `energy_scores_clouds` are the same kernel with documents as clouds; `training_scores_clouds` is its differentiable form for the loss. `reference_scores` is the slow float64 answer key that loops over pairs, for both kinds of document. `pooled` and `cosine_scores` are the cosine baseline |
| `retrieve.py` | `retrieve` scores all queries against all documents: length-sorted query batches, document chunks sized from a memory budget, top-k merged on the device, optional stage timings. With `sim="ed-cloud"` it takes a `DocCloud` and chunks length-sorted documents by token count. `retrieve_reference` does the same from the float64 formulas. `to_run` converts results to a `pytrec_eval` run |
| `encode.py` | `Encoder` runs the model: queries to a `QueryCloud` (token vectors stored without padding), documents to mean-pooled vectors, or with `encode_doc_clouds` to a `DocCloud` (the same layout). `embed_subset` encodes a named sample (`doc_clouds=True` adds the document clouds, cached in their own file) and `embed_full_corpus` the whole test set (in resumable parts); both cache under `cache/emb/`. `model_name` names result files |
| `data.py` | Downloads BEIR HotpotQA from the Hugging Face Hub; `load_queries`, `load_qrels` and `load_corpus` also take any other BEIR dataset name. `SPECS` defines the named samples. `draw_ids` picks query and document IDs, `build_subset` / `load_subset` materialise their text, `load_train_pairs` builds the 170,000 training pairs. Defines `ROOT` and `CACHE` |
| `metrics.py` | `evaluate`: NDCG, recall and MAP at k through `pytrec_eval`, rounded to 5 decimals like BEIR. `per_query_ndcg10`: unrounded per-query scores for paired comparisons |
| `timing.py` | `Stopwatch` and `timed` (wall clock that waits for the GPU), `device_name`, `env_info` |
| `prior_impl.py` | The prior work's `ed_calc` and `energy_distance`, copied unchanged from `gnatesan/mteb-evaluator`. Test oracle and benchmark baseline: **do not edit** |

### `scripts/` (entry points, each has a usage line in its docstring)

| File | What it does |
|---|---|
| `make_subset.py` | Builds the named samples and the training pairs |
| `train.py` | Fine-tunes DistilBERT with in-batch negatives using `--sim ed`, `--sim cos` or `--sim ed-cloud`. Evaluates on `dev20` after each epoch, keeps the best epoch in `--out`, resumes from `--out/state.pt` |
| `evaluate.py` | One model, one similarity, one device, on a named sample or on `--subset full` (7,405 queries against all 5.23M passages; about 80 min of encoding per model, resumable). `--dataset <name>` scores a HotpotQA-trained model out of domain on the whole test set of another BEIR dataset. `--sim ed-cloud` runs on the named samples only. Writes metrics, stage timings and per-query NDCG@10 to `results/<subset or dataset>/<model>/` |
| `check_equivalence.py` | Scores a sample four ways (float64 reference, CPU kernel, GPU kernel, GPU end to end) and passes only if every ranking difference is explained by float32 round-off. `--sims ed-cloud` adds the document-cloud score. Writes `results/equivalence/` |
| `benchmark.py` | Times each stage for `cos`, `ed` (ours) and `ed-prior` (the prior work's scoring loop); `--methods ed-cloud` adds the document-cloud score. Writes `results/benchmark/`. Run only when the GPUs and CPU are idle |
| `by_query_length.py` | NDCG@10 split by query length, ED-trained models against cosine-trained models, averaging several seeds per method. `--ed-sim ed-cloud` reads the document-cloud results |
| `log_to_wandb.py` | Uploads every trained model's settings, loss curve, dev and test metrics, plus summary tables, to the W&B dashboard. It replaces runs by name, so run it again after new experiments. Needs `uv run --group tracking` and a W&B login |

### `tests/`

| File | What it does |
|---|---|
| `test_energy.py` | Kernel equals the float64 reference and the prior implementation, on CPU and GPU; padding and token order do not matter; the self term does not change rankings; `retrieve` does not depend on batch or chunk size. The same for document clouds, plus: one-token documents give the single-vector score, the document self term does change rankings, the training scores have finite gradients |
| `test_data.py` | Sampling rules, checked on a small fake corpus (no download) |

### `data/subsets/`

`tiny.ids.json`, `small.ids.json`, `report50k.ids.json`, `dev20.ids.json`: the query and
document IDs that define each sample. These are the source of truth; `build_subset` reads
them if present and only draws new IDs if a file is missing.

### `docs/`

| File | What it does |
|---|---|
| `prior_work.md` | Summary of the report, the numbers being replicated, how the prior code computes the score, open questions for its author |
| `gpu_plan.md` | What runs on the GPU and why: the computation, the kernel design, the self-term result, precision choices |
| `next_steps.md` | Plans not yet built: more datasets (FEVER), faster encoding, other distances inside energy distance. Also the rules every ED-against-cosine comparison follows |

### `results/`

| Path | What it holds |
|---|---|
| `SUMMARY.md` | Hand-written summary of every result; update it when numbers change |
| `training/<model>.json` | Settings and per-epoch dev NDCG@10 from `train.py` |
| `report50k/<model>/`, `full/<model>/` | Output of `evaluate.py`: `<sim>_cuda.json`, and per-query NDCG@10 where saved |
| `arguana/`, `scifact/`, `nfcorpus/`, `fiqa/`, `scidocs/`, `fever/` | The same, for HotpotQA-trained models evaluated out of domain with `--dataset` |
| `report50k/by_query_length__<name>.json`, `full/by_query_length__<name>.json` | Output of `by_query_length.py` |
| `equivalence/<subset>__<model>.json` | Output of `check_equivalence.py` |
| `benchmark/<model>.json` | Output of `benchmark.py` |

### Not in the repository (git-ignored, created locally)

| Path | What it holds |
|---|---|
| `models/` | Trained weights, one folder per model named as in `results/SUMMARY.md`; training takes about 2 hours each |
| `cache/` | Materialised samples, training pairs, cached embeddings (16 GB per model for the full corpus) |
| `runs/` | Training logs, which `log_to_wandb.py` reads for the loss curves |

## Rules for changing this code

- **Accuracy comes before speed.** Any change to encoding or scoring must pass
  `scripts/check_equivalence.py` on `tiny`, `small` and `report50k` before its timings count.
- **Compare methods with the same seed.** A seed fixes the order of the training batches for
  both methods, and two seeds of one configuration can differ by 0.016 NDCG@10 on the full
  corpus. Do not read differences smaller than that from one or two seeds.
- **Scoring stays in float32.** A float16 matrix multiplication changed top-10 lists in a
  synthetic test. The query self term stays in float64 with a zeroed diagonal.
- **The query self term never changes a ranking** with single-vector documents. Do not spend
  effort accelerating it; `train.py` leaves it out of the loss for the same reason.
- **The document self term does change rankings** when documents are clouds (`ed-cloud`). It
  stays in the score and in the loss, in float64 at retrieval time like the query self term.
- **A model is scored the way it was trained.** `ed` models pool the document and `ed-cloud`
  models do not; scoring one with the other is a different experiment and must be labelled.
- **Queries include `[CLS]` and `[SEP]` and nothing is L2-normalised** for energy distance,
  to match the prior work.
- **Do not regenerate the sample ID files.** Results are only comparable on the same IDs.
- **Say which token limit a number uses.** Results exist at 128 tokens (the scripts' default)
  and at 512 tokens (`--max-seq-len 512`).
- **Results are named by model folder; caches are keyed by the weight file's modification
  time,** so a retrained model never reuses stale vectors.
- **Report numbers with their source.** The targets from the report are in
  `docs/prior_work.md` and the measured values in `results/SUMMARY.md`.
