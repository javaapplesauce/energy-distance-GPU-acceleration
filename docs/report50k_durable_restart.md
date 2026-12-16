# Report50k restart with persistent results

Run notebook: https://colab.research.google.com/drive/1gMCTxsq0od-gj2HS7Rq4WykeqA4i9hoU

Persistent results folder:
https://drive.google.com/drive/u/0/folders/1AuheJcbq_6tSBuALhu3EFplRlj9s8SUA

The earlier runtime was replaced and its raw ZIP disappeared. This restart
writes verified snapshots outside the disposable runtime after every completed
phase. Notebook saving and keeping a browser tab open are not substitutes for
persistent results storage.

## Before starting

1. Use a T4 and runtime version 2026.04 (Python 3.12); install the locked fused/dev
   groups. Upload the code snapshot and the released primary trained model archive.
2. Run the kernel, math, streaming-data, file-backed cache and persistence tests.
3. Mount Google Drive through Colab's Google authorization flow. Granting runtime
   access to Drive is a user action; never paste credentials into notebook code.
4. Write a unique probe JSON into `MyDrive/HPML_Energy_Distance/report50k_20261215_restart`.
   Open/read that file independently through Google Drive and check its nonce.
   Verify the code ZIP and setup test log are present there as well.
5. Only after that independent read succeeds, set `PERSISTENT_BACKUP_VERIFIED=True`
   and run the study synchronously in a notebook cell. Do not launch a detached job.

```bash
uv run --group fused --group dev python scripts/run_fused_trained_report.py \
  --out results/fused/report50k_durable_20261215 \
  --backup-root /content/drive/MyDrive/HPML_Energy_Distance/report50k_20261215_restart \
  --validation-timeout 3600 --resume
```

The runner refuses an unmounted Drive destination under `/content`. It snapshots
unit tests, tiny/small equivalence, PyTorch GPU quality, fused GPU quality,
report50k CPU/FP64 equivalence and balanced timing. Timings run only after the
quality gate passes. A timeout/failure is saved as incomplete and cannot count
as a correctness pass. The full CPU/FP64 phase has a one-hour limit.

Each ZIP is copied to a temporary destination, flushed, renamed and read back
with SHA-256 verification. `latest.json` points to the latest verified archive.
A session restart can restore completed phase outputs and skip those phases;
model hash, source hashes and settings must match. Temporary text/embedding
caches can be regenerated and are not included in result snapshots.

The paired benchmark additionally checkpoints raw samples after each completed
backend measurement, outside the timed interval. It marks partial runs as
running and retains partial records before a resumed timing phase starts again.
It uses three warmups and six measurements per backend, alternating AB/BA.
Encoding and persistent backup writes are outside the measured intervals.

## Large-cache storage

The 3,673,948 document tokens require 11,286,368,256 bytes in FP32. Optional
`--mmap-doc-clouds` now writes raw token values directly to one `.mmap.bin`
file plus a small `.mmap.pt` metadata file, without serialising a second 11 GB
tensor. Metadata is committed after the backing file is flushed; a mismatched
backing-file size fails loudly. This preserves encoder batches, token order,
FP32 values, masking and all scoring arithmetic. The CPU FP64 oracle converts
at most 64 document clouds at a time, preserving its literal distance formula.

## Limits

A runtime interruption can still lose the currently unfinished phase and its
regenerable embedding cache. Completed, successfully copied snapshots survive
runtime deletion. The independent Drive probe establishes that the destination
is cloud storage; a mount readback alone is not the only backup check. Storage
outages and quotas can still fail, and a backup failure stops continuation.

## Verified setup before Drive authorization

The fresh T4 ran 46 tests successfully in 34.19 seconds (five expected small-grid
occupancy warnings). Three local persistence/orchestration tests also pass,
including corruption rejection, restoring deleted local outputs, blocking timing
after a failed gate and skipping completed phases on resume. The uploaded core
source hashes match the local implementation. See
`results/fused/validation/t4_durable_restart_setup.json`.

## Verified launch on December 15

The independent Google Drive web preview matched probe nonce
`1eec8ca16f1a4c3db336ecbe201fcd97`; verification was recorded at
2026-12-15 23:32:09 UTC. The source ZIP and setup test log were also visible
in Drive. The mounted personal Drive account differs from the school account
used by the Drive connector, so verification used the Drive website.

The synchronous study is running. Drive already contains completed unit-test
and data-preparation snapshots and a `tiny_small_equivalence-started` snapshot.
The latest receipt was opened independently in Drive and its archive was visible.
This verifies persistent experiment outputs, not completion of report50k or any
new accuracy/speed claim. See `results/fused/validation/report50k_durable_launch.json`.

## December 15 validation repair and resume

Both GPU quality evaluations completed and were backed up, but the CPU/FP64
phase exited with signal 9 after about 52 seconds and an empty log. This is
consistent with memory pressure, not proof of an OOM kill. Inspection found
that the embedding diagnostic allocated a full 11 GB subtraction temporary
even with shared CPU/GPU embeddings (`--skip-cpu-encode`).

`embedding_max_abs_diff` now returns exact zero for the same tensor object and
compares distinct tensors in 4,096-row chunks. Scoring, encoding, reference
math and correctness tolerances are unchanged. Three targeted tests passed
on the Colab T4 runtime in 5.02 seconds. The original study status was retained
as `study_status_before_memory_fix.json`, and the source revision is recorded
in the resumed status. Completed GPU quality results are retained; tiny/small
equivalence is explicitly rerun with the repaired diagnostic. No timing result
is accepted before report50k correctness passes.

The Drive folder contains `validation_memory_fix.zip` (the changed checker,
helper and tests) and a verified `validation-memory-fix-*.zip` result snapshot.
For a fresh runtime, apply that source patch after extracting the original
source ZIP, then run the usual resume command. The model/source/settings
checks still apply. The current synchronous resume runs in notebook Cell 7;
its progress log is `results/fused/report50k_durable_20261215/resume_runner.log`.
