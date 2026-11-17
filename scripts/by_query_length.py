"""NDCG@10 by query length: ED-trained models with energy distance against cosine-trained
models with cosine, on the same queries.

The prior work's stored results show energy distance ahead on long queries (>20 words) and
behind on short ones (<13 words). This prints the same split for our models. Several models
per method (training seeds) are averaged per query before the two methods are compared.

For ``--subset full`` it reads the per-query scores that ``evaluate_full.py`` saved; for the
other subsets it scores the cached embeddings.

    uv run python scripts/by_query_length.py --ed-model models/ed-lr2e-05-s100 --cos-model models/cos-lr2e-05-s100
"""

import argparse
import json
import statistics
from pathlib import Path

import pytrec_eval

from edgpu.data import ROOT, load_queries, load_subset
from edgpu.encode import embed_subset, model_tag
from edgpu.retrieve import retrieve, to_run

parser = argparse.ArgumentParser()
parser.add_argument("--subset", default="report50k")
parser.add_argument("--ed-model", nargs="+", required=True)
parser.add_argument("--cos-model", nargs="+", required=True)
parser.add_argument("--device", default="cuda:1")
parser.add_argument("--name", default=None, help="label for the output file (default: the ED model names)")
args = parser.parse_args()


def per_query_ndcg10(model, sim):
    saved = ROOT / "results" / args.subset / model_tag(model) / f"{sim}_per_query_ndcg10.json"
    if saved.exists():
        return json.loads(saved.read_text())
    subset = load_subset(args.subset)
    emb = embed_subset(subset, model, args.device)
    run = to_run(*retrieve(sim, emb.queries, emb.docs, 100, args.device), emb.query_ids, emb.doc_ids)
    scores = pytrec_eval.RelevanceEvaluator(subset.qrels, {"ndcg_cut.10"}).evaluate(run)
    return {q: s["ndcg_cut_10"] for q, s in scores.items()}


def seed_average(models, sim):
    runs = [per_query_ndcg10(m, sim) for m in models]
    return {q: statistics.fmean(r[q] for r in runs) for q in runs[0]}


ed, cos = seed_average(args.ed_model, "ed"), seed_average(args.cos_model, "cos")
queries = load_queries()
words = {q: len(queries[q].split()) for q in ed}
buckets = {"all": lambda w: True, "< 13 words": lambda w: w < 13, "13-20 words": lambda w: 13 <= w <= 20,
           "> 20 words": lambda w: w > 20}

rows = []
print("| queries | n | ED NDCG@10 | cosine NDCG@10 | ED - cosine | 95% interval of the difference |")
print("|---|---|---|---|---|---|")
for name, keep in buckets.items():
    qs = [q for q in ed if keep(words[q])]
    diffs = [ed[q] - cos[q] for q in qs]
    mean = statistics.fmean(diffs)
    # Paired over queries: how much the difference would move with a different sample of questions.
    half = 1.96 * statistics.stdev(diffs) / len(diffs) ** 0.5
    rows.append({"queries": name, "n": len(qs), "ed": statistics.fmean(ed[q] for q in qs),
                 "cos": statistics.fmean(cos[q] for q in qs), "diff": mean, "ci95": [mean - half, mean + half]})
    r = rows[-1]
    print(f"| {name} | {r['n']:,} | {r['ed']:.5f} | {r['cos']:.5f} | {mean:+.5f} | {mean - half:+.4f} to {mean + half:+.4f} |")

label = args.name or "+".join(Path(m).name for m in args.ed_model)
out = ROOT / "results" / args.subset / f"by_query_length__{label}.json"
out.write_text(json.dumps({"ed_models": args.ed_model, "cos_models": args.cos_model, "rows": rows}, indent=2))
