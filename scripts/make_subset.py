"""Draw the named HotpotQA samples and cache their text.

    uv run python scripts/make_subset.py tiny small report50k dev20
"""

import argparse

from edgpu.data import SPECS, build_subset, load_train_pairs

parser = argparse.ArgumentParser()
parser.add_argument("names", nargs="+", choices=[*SPECS, "train_pairs"])
args = parser.parse_args()

for name in args.names:
    if name == "train_pairs":
        print(f"train_pairs: {len(load_train_pairs()):,} (query, gold document) pairs")
        continue
    s = build_subset(name)
    gold = {d for docs in s.qrels.values() for d in docs}
    print(f"{name}: {len(s.queries):,} queries, {len(s.corpus):,} documents ({len(gold):,} gold)")
