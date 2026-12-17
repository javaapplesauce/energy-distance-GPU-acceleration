#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
archive_dir=$(mktemp -d "${TMPDIR:-/tmp}/edcloud.XXXXXX")
trap 'rm -rf "$archive_dir"' EXIT
mkdir -p models
gh release download edcloud-models-s100 --repo javaapplesauce/energy-distance-GPU-acceleration --pattern '*.tar' --dir "$archive_dir"
python3 - "$archive_dir" <<'PY'
import sys, tarfile
from pathlib import Path
for archive in sorted(Path(sys.argv[1]).glob('*.tar')):
    with tarfile.open(archive) as stream:
        stream.extractall('models', filter='data')
print('Extracted checkpoints under models/. Verify hashes against results/fused/validation/model_release.json.')
PY
