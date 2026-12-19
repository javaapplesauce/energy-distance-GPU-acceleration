# HPML Final Project: GPU-Accelerated Energy Distance for Information Retrieval

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

## Team Information

**Team ID: 19**

| Member | UNI / GitHub | Main contribution |
| --- | --- | --- |
| Richard Li | rjl2194 / [@javaapplesauce](https://github.com/javaapplesauce) | Baseline replication, GPU pipeline and profiling |
| Sindhu Chalasani | sc5627 / [@sindhu-chalasani](https://github.com/sindhu-chalasani) | SVD features, winner prediction, query routing |
| Elton Cao | elc2200 / [@eltonc01](https://github.com/eltonc01) | Document-cloud representations, training and quality/cost evaluation |
| Soaiba Nuzhat | sn3093 / [@SoaibaN](https://github.com/SoaibaN) | Fused kernel and its evaluation |

### Contribution Statements

- Richard Li: I retrained and reproduced the prior HotpotQA baseline and designed the GPU scoring pipeline on the GPU. I built the benchmark and verified GPU rankings against the CPU and a float64 reference, and measured scoring on the 50,000-document sample at 8.79x faster than the CPU and 10.01x faster than the prior GPU loop, while documenting that encoding still dominates end-to-end time. I also ran the full-corpus, multi-seed and out-of-domain evaluations.
- Sindhu Chalasani: I built the SVD features of each query's token cloud and a classifier that predicts per query whether ED or cosine retrieves better, which I tested with nested cross-validation. I found that singular values predict the winner at chance and singular vectors do no better than query length, so routing did not give a reliable gain.
- Elton Cao: I built the document cloud ED, which keeps each passage as its token vectors instead of one averaged vector including the encoding, the GPU scorer and the training objective. I trained two models that reach NDCG@10 of 0.821 and 0.819, about 0.015 above pooled ED and cosine. I also validated the scores against a float64 reference and measured costs (133 s vs 1.8 s of scoring and 11 GB vs 0.15 GB of stored vectors).
- Soaiba Nuzhat: I developed the FlashAttention-inspired fused GPU kernel and the scripts used to compare it with the PyTorch scorer. I validated small-dataset rankings against a higher-precision reference, measured latency, and recovered the 50,000-document quality results, while documenting the unfinished large-scale validation and timing checks.

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/javaapplesauce/energy-distance-GPU-acceleration |
| Experiment tracking | [W&B dashboard](https://forge.coreweave.com/wandb/rjl2194-columbia-university/energy-distance-gpu/reports/Energy-distance-on-the-GPU-dashboard--VmlldzoxODQ1Nzk5OA) |
| Final report | `deliverables/Team19_HPML_Final_Report.pdf` |
| Final presentation | `deliverables/Team19_HPML_Final_Presentation.pptx` |

## 1. Problem Statement

We optimize inference-time passage retrieval: the scoring and ranking stage after text
encoding in an embedding-based RAG pipeline. Energy distance compares a question's token cloud
with a passage instead of comparing two pooled vectors, which costs many more distance
computations and much more memory traffic. We reproduce the prior HotpotQA results, move the
whole scoring pipeline to the GPU, test whether SVD features of a question can route it to the
better method, keep passages as token clouds, and fuse the post-matmul work into one kernel.

## 2. Model and Setup

- Model: `distilbert-base-uncased`, 768 features per token, fine-tuned separately for cosine, pooled-document ED and document-cloud ED. Main comparisons use 128 tokens and loss scale 100.
- Training: in-batch negatives, batch 16, 10 epochs, AdamW 2e-5, seeds 42 and 43; the best epoch is chosen on `dev20`. Details: [results summary](results/SUMMARY.md).
- Framework: PyTorch 2.10.0+cu128 and Transformers; Numba-CUDA for the fused kernel and scikit-learn for the routing analysis. [uv.lock](uv.lock) pins every version; [requirements.txt](requirements.txt) is its export.
- Dataset: [BEIR HotpotQA](https://huggingface.co/datasets/BeIR/hotpotqa) ([CC BY-SA 4.0](https://hotpotqa.github.io/)): multi-hop questions over Wikipedia passages.
- Samples: tiny = 50 queries / 100 documents; small = 50 / 1,000; report50k = 7,405 / 50,000; full = 7,405 / 5,233,329. The [sample IDs](data/subsets/) are committed and must not be regenerated.
- Changes from the prior implementation: vectorized scoring, length-sorted batches, chunked top-k on the GPU, document clouds, SVD routing and the fused kernel. The prior scoring code is kept unchanged as a test oracle; see [NOTICE](NOTICE).
- Baseline hardware: i9-10920X (12 threads), RTX 2080 Ti 11 GB and TITAN V 12 GB, driver 535.230.02, CUDA 12.8 wheels.
- Fused-kernel hardware: Colab T4, driver 580.82.07. float32 scoring, float64 self terms, TF32 off; batch 128, 4 GB chunks, k = 1,000.

## 3. Baseline, Bottleneck and Optimizations

**Baseline:** pooled-ED scoring and top-k on report50k takes 15.52 s on the CPU and 1.77 s on
an RTX 2080 Ti. Encoding takes about 49 s either way and dominates the end-to-end time.
Document clouds multiply both the scoring work and the stored vectors by about 73. The design
is in [docs/gpu_plan.md](docs/gpu_plan.md); operator times from the profiler are in
[results/fused/profiler_observations.json](results/fused/profiler_observations.json).

| Hypothesis | Optimization / study | Expected effect | Measured effect |
| --- | --- | --- | --- |
| Host overhead and padding waste time | Vectorized scoring, length sorting, GPU top-k | Lower scoring latency | 8.79x faster than the CPU; encoding still dominates |
| Query geometry identifies the better scorer | SVD features + nested-CV logistic regression | Better quality through routing | Singular values at chance; directions no better than query length |
| Pooling loses document structure | Train and score token clouds | Higher quality at higher cost | NDCG@10 0.82076 / 0.81889 over two seeds; scoring 75x slower |
| Post-matmul passes add memory traffic | Fused Numba kernel | Lower scoring latency | 5.22% lower on `small`; report50k timing not run |

## 4. Results Summary

| Comparison | Baseline | Optimized | Change | Source |
| --- | --- | --- | --- | --- |
| Pooled-ED report50k scoring + top-k, CPU vs RTX 2080 Ti | 15.5186 s | 1.7661 s | 8.79x | [benchmark](results/benchmark/ed-lr2e-05-s100.json) |
| Seed-42 report50k NDCG@10, cosine vs document-cloud ED | 0.80537 | 0.82076 | +0.01539 | [cosine](results/report50k/cos-lr2e-05-s100/cos_cuda.json), [cloud](results/report50k/edcloud-lr2e-05-s100/ed-cloud_cuda.json) |
| Document-cloud scoring + top-k on `small`, PyTorch vs fused (median) | 752.11 ms | 712.84 ms | 5.22% lower | [timings](results/fused/trained_t4_20261215/tiny_small_summary.json) |
| Fused report50k NDCG@10 | 0.82076 | 0.82076 | equal | [summary](results/fused/submission_evidence_20261216.json) |
| Fused report50k Recall@100 | 0.95165 | 0.95165 | equal | [summary](results/fused/submission_evidence_20261216.json) |

**Measurement:** pooled ED uses report50k, 128 tokens, batch 128, k = 1,000, one warm-up and
five repetitions of synchronized wall time, excluding encoding and metrics. The fused
comparison uses the same checkpoint and cached GPU embeddings, 3 warm-ups and 6 runs per
backend in alternating order, excluding encoding, compilation and metrics. The report50k
quality numbers come from one pass per backend.

**Headline:** GPU scoring is 8.8x faster than the CPU; document clouds raise report50k
NDCG@10 by about 0.015 over both pooled methods; the fused kernel keeps every report50k metric
identical and is 5% faster on `small`.

## 5. Repository Structure

```text
.
├── README.md, LICENSE, NOTICE
├── pyproject.toml, uv.lock, requirements.txt
├── configs/              # defaults for the run scripts
├── scripts/              # data, training, evaluation, checks, benchmarks, analysis
├── src/edgpu/            # encoding, scoring, retrieval, fused kernel, analysis
├── tests/                # CPU/GPU correctness and analysis tests
├── data/subsets/         # sample IDs
├── results/              # result JSONs and the results summary
├── docs/                 # GPU design and the prior work
└── report/               # IEEE report source
```

`models/`, `cache/` and `runs/` are created locally and not committed.

## 6. How to Reproduce

### 6.1 Environment

Python 3.12 and an NVIDIA GPU. report50k document clouds take about 11.3 GB in float32;
`--mmap-doc-clouds` keeps them in a file instead of RAM (about 22.6 GB of disk).

```bash
git clone https://github.com/javaapplesauce/energy-distance-GPU-acceleration.git
cd energy-distance-GPU-acceleration
uv sync --locked --group fused --group analysis --group tracking
uv run --locked --group analysis pytest
```

Without uv:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt
pip install --no-deps -e .
```

### 6.2 Data and checkpoints

```bash
bash scripts/download_dataset.sh       # HotpotQA text, qrels and training pairs for the committed samples
bash scripts/download_checkpoints.sh   # trained document-cloud models into models/ (needs the GitHub CLI)
```

Checkpoint hashes are in [results/fused/validation/model_release.json](results/fused/validation/model_release.json).

### 6.3 Training

```bash
uv run python scripts/train.py --sim ed       --scale 100 --device cuda:0 --out models/ed-lr2e-05-s100
uv run python scripts/train.py --sim cos      --scale 100 --device cuda:1 --out models/cos-lr2e-05-s100
uv run python scripts/train.py --sim ed-cloud --scale 100 --device cuda:0 --out models/edcloud-lr2e-05-s100
```

Each run takes about two hours on a 2080 Ti or TITAN V. Other seeds, the 512-token limit and
loss scale 20 use `--seed 43`, `--max-seq-len 512` and `--scale 20`.

### 6.4 Baseline and optimized runs

```bash
bash scripts/run_baseline.sh       # document-cloud scoring with PyTorch
bash scripts/run_optimized.sh      # the same with the fused kernel
SUBSET=report50k bash scripts/run_baseline.sh
SUBSET=report50k bash scripts/run_optimized.sh
```

[configs/submission.env](configs/submission.env) sets the defaults; `MODEL`, `DEVICE`, `SUBSET`
and `OUT_ROOT` can be overridden. Outputs go to `results/reproduced/baseline/` and
`results/reproduced/optimized/`.

### 6.5 Evaluation and correctness

```bash
uv run python scripts/evaluate.py --subset report50k --model models/ed-lr2e-05-s100 --sim ed --device cuda:0
uv run python scripts/evaluate.py --subset full --model models/ed-lr2e-05-s100 --sim ed --device cuda:0
uv run python scripts/check_equivalence.py --subset tiny small --model models/ed-lr2e-05-s100
uv run --locked --group fused python scripts/check_equivalence.py --subset tiny small --sims ed-cloud \
    --model models/edcloud-lr2e-05-s100 --gpu cuda:0 --cloud-backend numba --skip-cpu-encode --mmap-doc-clouds
```

`check_equivalence.py` scores a sample with a float64 reference, the CPU and the GPU, and
passes only if every top-10 difference is a near-tie within float32 round-off. The full corpus
takes about 80 minutes of encoding per model and resumes if interrupted. Every command for
the analyses is in [results/SUMMARY.md](results/SUMMARY.md#reproduce).

### 6.6 Profiling and the headline timing

```bash
uv run --locked --group fused python scripts/benchmark.py --model models/ed-lr2e-05-s100 --methods ed ed-prior
uv run --locked --group fused python scripts/benchmark_ablation.py --model models/ed-lr2e-05-s100
uv run --locked --group fused python scripts/benchmark_fused.py --model models/edcloud-lr2e-05-s100 --subset small \
    --device cuda:0 --out results/reproduced/profile --profile-retrieval
uv run --locked --group fused python scripts/benchmark_fused_balanced.py --model models/edcloud-lr2e-05-s100 \
    --subset tiny small --device cuda:0 --warmup 3 --reps 6 --mmap-doc-clouds --out results/reproduced/balanced.json
```

`benchmark_ablation.py` adds our changes to the prior loop one at a time;
`benchmark_fused.py` writes PyTorch Profiler Chrome traces (open them in Perfetto);
`benchmark_fused_balanced.py` times both backends in alternating order. Run benchmarks on an
idle GPU; the speedup depends on the hardware.

## 7. Experiment Tracking

- Dashboard: [Weights & Biases](https://forge.coreweave.com/wandb/rjl2194-columbia-university/energy-distance-gpu/reports/Energy-distance-on-the-GPU-dashboard--VmlldzoxODQ1Nzk5OA), one run per trained model with its settings, loss curve, dev and test metrics, plus summary tables.
- Upload: `uv run --locked --group tracking python scripts/log_to_wandb.py --entity rjl2194-columbia-university` after `wandb login`. Runs are replaced by name.
- Stored results: [results summary](results/SUMMARY.md), [fused results](results/fused/submission_evidence_20261216.json), [paired timings](results/fused/trained_t4_20261215/tiny_small_summary.json).

## 8. Correctness, Trade-offs and Observations

- Correctness: on `tiny` and `small` the fused kernel matches the literal float64 reference on every query (50/50 identical top-10 lists, largest score error 4.0e-6 and 4.5e-6). On report50k every top-10 difference between CPU and GPU is a near-tie within float32 round-off: 16 of 7,405 questions for pooled ED, 2 for cosine and 8 for document clouds.
- Baseline: GPU top-k and vectorized scoring remove host work; encoding still limits end-to-end speed.
- Document clouds: better report50k quality at 75x the scoring time and 73x the stored vectors. The full corpus would need over 1 TB of vectors and a two-stage scorer, which is not built.
- Fusion: only the work after the matrix multiplication is fused; the multiplication and its output buffer remain. It borrows FlashAttention's idea of avoiding memory round trips, not its algorithm.
- Precision: float32 scoring and float64 self terms throughout; float16 changed top-10 lists in a synthetic test and is not used.
- Not finished: the float64 check and the repeated timing of the fused kernel on report50k; the Colab session lost GPU access before they completed.

## 9. AI Use Disclosure
**Did your team use any AI tool in this project?**
- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Claude, ChatGPT | We drafted the report and the presentation ourselves. We used AI to correct grammar and to make our prose more formal, in the style of a conference paper. We also used it to check the slides against the course's presentation requirements, and we accepted some of its suggested rewording of slide text. We used AI to clean up and reorganize code we had written, to find and fix bugs, and to format results and refine figures & visuals. All analysis was done by team members. | Code cleanup and prose editing affected most files. | We reviewed each suggestion and kept only wording that matched our intentions and results, we always reran the test suite when fixing bugs, and we compared all reported numbers in result-formatting against the raw result files. |

By submitting, the team confirms that the analysis, interpretations, and
conclusions are our own and that all AI assistance is disclosed above.

## 10. License and Citation

Released under the **Apache License 2.0**; see [LICENSE](LICENSE) and [NOTICE](NOTICE). The
copied prior code keeps its upstream attribution. Datasets, checkpoints and dependencies keep
their own terms.

```bibtex
@misc{team192026hpml,
  title = {GPU-Accelerated Energy Distance for Information Retrieval},
  author = {Li, Richard and Chalasani, Sindhu and Cao, Elton and Nuzhat, Soaiba},
  year = {2026},
  note = {HPML Fall 2026 Final Project, Columbia University},
  url = {https://github.com/javaapplesauce/energy-distance-GPU-acceleration}
}
```

Background: [prior work](docs/prior_work.md), [GPU design](docs/gpu_plan.md), [all results](results/SUMMARY.md).
