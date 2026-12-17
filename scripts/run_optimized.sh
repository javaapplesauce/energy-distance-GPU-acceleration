#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/submission.env
uv run --locked --group fused python scripts/evaluate.py --subset "$SUBSET" --model "$MODEL" --sim ed-cloud --device "$DEVICE" --cloud-backend numba --mmap-doc-clouds --out-root "$OUT_ROOT/optimized"
