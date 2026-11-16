"""NDCG@10 by query length: the ED-trained model with energy distance against the
cosine-trained model with cosine, on the same queries.

The prior work's stored results show energy distance ahead on long queries (>20 words) and
behind on short ones (<13 words). This prints the same split for our models.

    uv run python scripts/by_query_length.py --ed-model models/ed-lr2e-05-s100 --cos-model models/cos-lr2e-05-s100
"""

import argparse
import json
import statistics

import pytrec_eval

from edgpu.data import ROOT, load_subset
from edgpu.encode import embed_subset
from edgpu.retrieve import retrieve, to_run

parser = argparse.ArgumentParser()
parser.add_argument("--subset", default="report50k")
parser.add_argument("--ed-model", required=True)
parser.add_argument("--cos-model", required=True)
parser.add_argument("--device", default="cuda:1")
args = parser.parse_args()

subset = load_subset(args.subset)
evaluator = pytrec_eval.RelevanceEvaluator(subset.qrels, {"ndcg_cut.10"})


def per_query_ndcg10(model, sim):
    emb = embed_subset(subset, model, args.device)
    run = to_run(*retrieve(sim, emb.queries, emb.docs, 100, args.device), emb.query_ids, emb.doc_ids)
    return {q: s["ndcg_cut_10"] for q, s in evaluator.evaluate(run).items()}


ed, cos = per_query_ndcg10(args.ed_model, "ed"), per_query_ndcg10(args.cos_model, "cos")
words = {q: len(text.split()) for q, text in subset.queries.items()}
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

out = ROOT / "results" / args.subset / "by_query_length.json"
out.write_text(json.dumps({"ed_model": args.ed_model, "cos_model": args.cos_model, "rows": rows}, indent=2))
