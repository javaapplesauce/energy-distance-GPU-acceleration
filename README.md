# HPML Final Project: GPU-Accelerated Energy Distance for Information Retrieval

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

## Team Information

**Team ID: 19**

| Member | UNI / GitHub | Main contribution |
| --- | --- | --- |
| Richard Li | rjl2194 / [@javaapplesauce](https://github.com/javaapplesauce) | Baseline replication, GPU pipeline and profiling |
| Sindhu Chalasani | sc5627 / [@sindhu-chalasani](https://github.com/sindhu-chalasani) | SVD features, winner prediction, query routing; report skeleton |
| Elton Cao | elc2200 / [@eltonc01](https://github.com/eltonc01) | Document-cloud representations, training and quality/cost evaluation |
| Soaiba Nuzhat | sn3093 / [@SoaibaN](https://github.com/SoaibaN) | Fused kernel, controlled evaluation, persistent backups and extension documentation |

### Contribution Statements

- **Richard Li:** [Richard: add your own 2–4 sentence contribution statement, naming files and workflow steps.]
- **Sindhu Chalasani:** [Sindhu: add your own 2–4 sentence contribution statement, naming files and workflow steps.]
- **Elton Cao:** [Elton: add your own 2–4 sentence contribution statement, naming files and workflow steps.]
- **Soaiba Nuzhat:** I developed the FlashAttention-inspired fused GPU kernel and the scripts used to compare it with the PyTorch scorer. I validated small-dataset rankings against a higher-precision reference, measured latency, and recovered the 50,000-document quality results, while documenting the unfinished large-scale validation and timing checks.

All 4 members have GitHub-attributed commits. The 3 statement placeholders above
are intentionally awaiting the members' own wording; they must be completed before submission.

## Submission Links

| Item | Link / status |
| --- | --- |
| GitHub repository | https://github.com/javaapplesauce/energy-distance-GPU-acceleration — public visibility still pending |
| Experiment-tracking dashboard | [W&B dashboard](https://forge.coreweave.com/wandb/rjl2194-columbia-university/energy-distance-gpu) — logged-out access needs verification |
| Final report | Not deposited yet; required path: `deliverables/Team19_HPML_Final_Report.pdf` |
| Final presentation | Not deposited yet; required path: `deliverables/Team19_HPML_Final_Presentation.pptx` |

The final files in `deliverables/` must be identical to the CourseWorks uploads.

## 1. Problem Statement

We optimize inference-time passage retrieval, the scoring and ranking stage after
text encoding in an embedding-based RAG pipeline. Energy distance compares token
clouds rather than only pooled vectors, but increases pairwise computation and
memory traffic. We reproduce prior HotpotQA results, accelerate the GPU pipeline,
study SVD-based routing, and evaluate document-cloud representations. Optional
post-matmul fusion reduces separate GPU operations without changing the model or score.

## 2. Model and Setup

- **Model:** `distilbert-base-uncased`, 768 features per token. Cosine, pooled-document ED and document-cloud ED have objective-specific trained checkpoints. Main comparisons use 128 tokens and loss scale 100.
- **Training context:** in-batch negatives, batch 16, 10 epochs, AdamW 2e-5, seeds 42/43; best epoch selected on `dev20`. Training details and controls: [results summary](results/SUMMARY.md).
- **Framework:** PyTorch 2.10.0+cu128, Transformers; optional Numba-CUDA fusion and scikit-learn routing. [uv.lock](uv.lock) is the authoritative resolution; [requirements.txt](requirements.txt) is its pinned export.
- **Dataset:** [BEIR HotpotQA](https://huggingface.co/datasets/BeIR/hotpotqa), questions, Wikipedia titles/passages and relevance labels. Multi-hop questions motivate preserving several aspects in token clouds. [HotpotQA source and CC BY-SA 4.0 license](https://hotpotqa.github.io/); dataset terms are separate from code licensing.
- **Samples:** tiny = 50 queries / 100 documents; small = 50 / 1,000; report50k = 7,405 / 50,000; full = 7,405 / 5,233,329. [Committed IDs](data/subsets/) are authoritative and must not be regenerated. Full-corpus document-cloud evaluation is unmeasured.
- **Changes from prior implementation:** vectorized scoring, length ordering, chunked device-side top-k, document clouds, SVD routing and optional post-matmul fusion. The copied prior oracle is unchanged; see [NOTICE](NOTICE).
- **Baseline hardware:** i9-10920X, 12 CPU threads; RTX 2080 Ti 11 GB / TITAN V 12 GB; torch 2.10.0+cu128, CUDA wheel runtime 12.8, driver 535.230.02. Training GPU and scoring objective are confounded; controls are documented in the results summary.
- **Fused hardware:** Colab T4, driver 580.82.07; torch 2.10.0+cu128 / CUDA 12.8. FP32 scoring, FP64 self terms, TF32 off; batch 128, 4 GB chunks, k=1,000 (100 on tiny).

## 3. Baseline, Bottleneck and Optimizations

**Baseline:** pooled ED report50k scoring/top-k takes 15.5186 s on CPU versus
1.7661 s on RTX 2080 Ti. Encoding takes about 49.44 s separately, limiting total
pipeline speedup. Document clouds increase scoring work and vector storage.
[GPU diagnosis](docs/gpu_plan.md) and [short exploratory profiler observations](results/fused/exploratory/profiler_observations.json)
document the phases; overlapping profiler ranges must not be added as percentages.

| Hypothesis | Optimization / study | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| Avoid host overhead and padded work | Vectorized scoring, length ordering, GPU top-k | Lower scoring latency | 8.79× GPU/CPU scoring ratio; encoding still dominates pooled retrieval |
| Query geometry may identify the better scorer | SVD features + nested-CV logistic regression | Better quality through routing | Singular values near chance; directions comparable to query length |
| Pooling loses document structure | Train and score token clouds | Higher quality, greater cost | NDCG@10 0.82076 / 0.81889 over 2 seeds; costly cloud scoring |
| Distance conversion and averaging add memory traffic | Optional fused `numba` backend | Lower post-matmul overhead | Small-workload latency 5.22% lower, preliminary; large speedup unverified |

## 4. Results Summary

| Metric / comparison | Baseline | Optimized | Change | Source |
| --- | --- | --- | --- | --- |
| Pooled ED report50k scoring + top-k: CPU vs RTX 2080 Ti | 15.5186 s | 1.7661 s | 8.79× | [benchmark](results/benchmark/ed-lr2e-05-s100.json) |
| Seed-42 report50k NDCG@10: cosine vs trained cloud ED | 0.80537 | 0.82076 | +0.01539 | [cosine](results/report50k/cos-lr2e-05-s100/cos_cuda.json), [cloud](results/report50k/edcloud-lr2e-05-s100/ed-cloud_cuda.json) |
| Trained small cloud scoring + top-k median: PyTorch vs fused | 752.11 ms | 712.84 ms | 5.22% lower latency, preliminary | [timing summary](results/fused/trained_t4_20261215/tiny_small_summary.json) |
| Fused report50k NDCG@10 | 0.82076 | 0.82076 | Equal | [evidence](results/fused/submission_evidence_20261216.json) |
| Fused report50k Recall@100 | 0.95165 | 0.95165 | Equal | [evidence](results/fused/submission_evidence_20261216.json) |

**Measurement method:** pooled ED uses report50k, 128 tokens, batch 128,
k=1,000, FP32/FP64 self terms, 1 warmup and 5 repetitions; synchronized wall time,
encoding/metrics excluded. The trained fused comparison uses the same cloud
checkpoint and cached GPU embeddings, 50 queries × 1,000 documents, 3 warmups and
6 measurements/backend, alternating AB/BA. It excludes encoding, compilation,
metrics and backup writes. Exact hardware is in Section 2 and source JSONs.
Large quality results use 1 pass/backend on 7,405 × 50,000, not repeated timing.

**Headline:** GPU pooled scoring is faster than CPU; document clouds improve
report50k ranking; fusion shows preliminary small-workload gains and matching
large-scale quality, but its full report50k numerical gate and repeated timing
remain incomplete.

## 5. Repository Structure

```text
.
├── README.md, LICENSE, NOTICE
├── pyproject.toml, uv.lock, requirements.txt
├── configs/              # reproduction wrapper settings
├── scripts/              # data, train, evaluate, validate, profile
├── src/edgpu/            # encoding, scores, retrieval, fusion, analysis
├── tests/                # CPU/GPU correctness and analysis checks
├── data/subsets/         # sample IDs; not dataset text
├── notebooks/            # Colab workflows
├── results/              # source JSONs, figures and validation evidence
├── docs/                 # methods, recovery workflow, drafts
└── report/               # IEEE report source
```

`models/`, `cache/`, `runs/`, `.venv/` and runtime W&B files are ignored.
Download external datasets and checkpoints; do not commit them.
`deliverables/` will hold finalized report/presentation files.

## 6. How to Reproduce

### 6.1 Environment

Use Python 3.12 and Linux/NVIDIA CUDA for the recorded GPU experiments. The T4
has 16 GB VRAM; report50k cloud vectors take about 11.3 GB FP32 storage, and
file-backed preparation can need about 22.6 GB temporary disk. CPU checks do not
reproduce GPU timings.

```bash
git clone https://github.com/javaapplesauce/energy-distance-GPU-acceleration.git
cd energy-distance-GPU-acceleration
uv sync --locked --group fused --group analysis --group tracking
uv run --locked --group analysis pytest
```

Prefer uv: it preserves the cu128 PyTorch source. A Linux/Python 3.12 pip alternative:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt
pip install --no-deps -e .
```

The lockfile defines the reproducible target environment. Historical run metadata
is retained in source JSONs; this export does not retroactively verify every
historical transitive version or imply new GPU measurements.

### 6.2 Data

```bash
bash scripts/download_dataset.sh
bash scripts/download_checkpoints.sh
```

The first command downloads BEIR HotpotQA text/qrels and training pairs into
ignored caches, using committed IDs. The second requires GitHub CLI and Python
3.12; while the repository is private, `gh auth login` is required. It extracts
[released cloud checkpoints](https://github.com/javaapplesauce/energy-distance-GPU-acceleration/releases/tag/edcloud-models-s100)
under `models/`. Reference hashes: [release manifest](results/fused/validation/model_release.json).
Training and other model commands remain in [the original run guide](docs/original_readme.md).

### 6.3 Baseline and Optimized Runs

```bash
# Identical model, subset and score; only the backend differs.
bash scripts/run_baseline.sh
bash scripts/run_optimized.sh
# Larger quality evaluation; not repeated timing:
SUBSET=report50k bash scripts/run_baseline.sh
SUBSET=report50k bash scripts/run_optimized.sh
```

[configs/submission.env](configs/submission.env) sets defaults. Override `MODEL`,
`DEVICE`, `SUBSET` or `OUT_ROOT` in the shell. Default outputs are
`results/reproduced/baseline/` and `results/reproduced/optimized/`.

### 6.4 Evaluation

```bash
uv run --locked --group fused python scripts/check_equivalence.py --subset tiny small --sims ed-cloud --model models/edcloud-lr2e-05-s100 --gpu cuda:0 --cloud-backend numba --skip-cpu-encode --mmap-doc-clouds
```

This checks scoring on shared GPU-encoded inputs, not CPU encoder equivalence.
For full-scope checks and long runs, follow [the durable restart workflow](docs/report50k_durable_restart.md).
Do not repeat frozen component-confirmation experiments; see [AGENTS.md](AGENTS.md).

### 6.5 Profiling

```bash
uv run --locked --group fused python scripts/benchmark_fused.py --model models/edcloud-lr2e-05-s100 --subset small --device cuda:0 --out results/reproduced/profile --profile-retrieval
```

View generated PyTorch Profiler Chrome traces in Perfetto or Chrome tracing.
Use a new output directory; profiling is untimed and separate from benchmark samples.

### 6.6 Quickstart: Headline Result

After environment/data/checkpoint setup and the 6.4 correctness check, reproduce
the preliminary small-workload protocol:

```bash
uv run --locked --group fused python scripts/benchmark_fused_balanced.py --model models/edcloud-lr2e-05-s100 --subset tiny small --device cuda:0 --warmup 3 --reps 6 --batch-queries 128 --budget-gb 4 --mmap-doc-clouds --out results/reproduced/balanced.json
```

Setup/cache duration depends on downloads and hardware; no verified end-to-end
quickstart duration is available. Hardware may change the observed speedup.
These measurements remain preliminary under the repository's full-equivalence
rule. Read stored evidence in Section 4 and [results/SUMMARY.md](results/SUMMARY.md)
without GPU access; no completed report50k fused speedup is claimed.

## 7. Experiment Tracking

- **Platform/dashboard:** [Weights & Biases](https://forge.coreweave.com/wandb/rjl2194-columbia-university/energy-distance-gpu).
- **Upload command:** `uv run --locked --group tracking python scripts/log_to_wandb.py --entity rjl2194-columbia-university`, after W&B login. It replaces runs by name; coordinate with the run owner before uploading.
- **Comparison labels:** fused JSONs identify `torch` and `numba`; training runs use model names. Public comparison-view access and dashboard baseline/optimized tags remain to be verified.
- **Stored evidence:** [main results](results/SUMMARY.md), [fusion status](results/fused/submission_evidence_20261216.json), [paired timing samples](results/fused/trained_t4_20261215/tiny_small_summary.json).
- **Outstanding:** verify logged-out dashboard access. If public hosting is unavailable, provide the class-permitted static export under `results/dashboard/`. The existing JSONs are not claimed to be a complete dashboard export.

## 8. Correctness, Trade-offs and Observations

**Checks:** trained tiny/small comparisons cover all documents/queries with the
literal FP64 reference; 50/50 top-10 lists match on each sample. Maximum fused
score errors are about 4.00e-6 (tiny) and 4.47e-6 (small), on shared GPU embeddings.
[Trained evidence](results/fused/trained_t4_20261215/README.md) documents scope;
the checker uses round-off bounds to explain near ties rather than assuming bitwise equality.

- **Baseline:** GPU top-k and vectorized scoring reduce host work; encoding still limits pooled end-to-end speed.
- **Cloud trade-off:** better report50k quality costs pairwise computation and storage. Full-corpus cloud results are unmeasured.
- **Fusion scope:** distance conversion and means are fused after matrix multiplication; GEMM and the dot-product buffer remain. Inspired by FlashAttention memory efficiency, not the attention algorithm.
- **Precision:** FP32 scoring and FP64 self terms; no mixed-precision speed claim. Summation differences can reorder near ties.
- **Unfinished:** report50k CPU/GPU/FP64 validation and dependent repeated timing. Colab interruptions and GPU usage limits blocked completion; no pass or numerical failure was established for that gate.
- **Quality is not numerical proof:** all 15 large aggregate metrics and 7,405 per-query NDCG values match, but that alone proves neither identical scores nor identical rankings.

![Exploratory synthetic/public-model results; not trained report50k speedup](results/fused/exploratory/fused_exploratory_results.png)

The figure is exploratory. Use Section 4's trained source JSONs for the reported
small timing and large quality results. Routing/transfer limitations are in
[results/SUMMARY.md](results/SUMMARY.md).

## 9. AI Use Disclosure

- [x] Yes, AI tools were used as described below.

| Tool | Use | Files / sections affected | Checks and limits |
| --- | --- | --- | --- |
| ChatGPT / Codex | Kernel assistance, debugging, benchmark/test tooling, Colab recovery, analysis explanations, report/slide/documentation drafting | `src/edgpu/fused.py`, fused scripts/tests/notebook, `results/fused/`, `docs/drafts/`, README and submission wrappers | Tiny/small GPU reference checks, saved quality comparisons and paired timing evidence. Full report50k numerical validation is incomplete. New GPU reruns are not implied by documentation edits. |

**Team review required:** members must add other tools/uses from their own work.
This records known assistance, not a claim that other parts used no AI. Put the
team-reviewed disclosure in the final report appendix. Submission confirms that
the team understands and owns the analysis and conclusions.

## 10. License and Citation

Released under **Apache License 2.0**; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
Copied prior code retains upstream attribution. External datasets, checkpoints
and dependencies retain their respective terms.

```bibtex
@misc{team192026hpml,
  title = {GPU-Accelerated Energy Distance for Information Retrieval},
  author = {Li, Richard and Chalasani, Sindhu and Cao, Elton and Nuzhat, Soaiba},
  year = {2026},
  note = {HPML Fall 2026 Final Project, Columbia University},
  url = {https://github.com/javaapplesauce/energy-distance-GPU-acceleration}
}
```

**Contact:** open a GitHub issue. [Prior work](docs/prior_work.md),
[original run guide](docs/original_readme.md), [technical file map](AGENTS.md).
