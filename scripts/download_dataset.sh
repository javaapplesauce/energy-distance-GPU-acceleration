#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
uv run --locked python scripts/make_subset.py tiny small report50k dev20 train_pairs
