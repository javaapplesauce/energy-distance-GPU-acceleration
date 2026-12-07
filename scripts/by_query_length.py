"""NDCG@10 by query length: ED-trained models with energy distance against cosine-trained
models with cosine, on the same queries.

The prior work's stored results show energy distance ahead on long queries (>20 words) and
behind on short ones (<13 words). This prints the same split for our models. Several models
per method (training seeds) are averaged per query before the two methods are compared.

It reads the per-query scores that ``evaluate.py`` saves, and falls back to scoring the
cached embeddings for results that predate them.

    uv run python scripts/by_query_length.py --subset full --name seed42 \
        --ed-model models/ed-lr2e-05-s100 --cos-model models/cos-lr2e-05-s100
    uv run python scripts/by_query_length.py --dataset arguana --name seed42 \
        --ed-model models/ed-lr2e-05-s100 --cos-model models/cos-lr2e-05-s100
    uv run python scripts/by_query_length.py --subset report50k --name edcloud-vs-ed-seed42 --ed-sim ed-cloud \
        --ed-model models/edcloud-lr2e-05-s100 --cos-model models/ed-lr2e-05-s100 --cos-sim ed
"""

import argparse
import json
import statistics

from edgpu.data import ROOT, load_queries, load_subset
from edgpu.encode import embed_subset, model_name
from edgpu.metrics import per_query_ndcg10
from edgpu.retrieve import retrieve, to_run

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default="hotpotqa", help="BEIR dataset name; others than hotpotqa have no samples")
parser.add_argument("--subset", default="report50k")
parser.add_argument("--ed-model", nargs="+", required=True)
parser.add_argument("--cos-model", nargs="+", required=True)
parser.add_argument("--ed-sim", default="ed", choices=["ed", "ed-cloud"],
                    help="how the ED models were scored: single-vector documents or document clouds")
parser.add_argument("--cos-sim", default="cos", choices=["cos", "ed"],
                    help="how the second group is scored; 'ed' compares document clouds with single-vector ED models")
parser.add_argument("--device", default="cuda:1")
parser.add_argument("--name", default=None, help="label for the output file (default: the ED model names)")
args = parser.parse_args()
folder = ROOT / "results" / (args.subset if args.dataset == "hotpotqa" else args.dataset)


def scores(model, sim):
    saved = folder / model_name(model) / f"{sim}_per_query_ndcg10.json"
    if saved.exists():
        return json.loads(saved.read_text())
    subset = load_subset(args.subset)
    emb = embed_subset(subset, model, args.device, doc_clouds=sim == "ed-cloud")
    docs = emb.doc_clouds if sim == "ed-cloud" else emb.docs
    run = to_run(*retrieve(sim, emb.queries, docs, 100, args.device), emb.query_ids, emb.doc_ids)
    return per_query_ndcg10(subset.qrels, run)


def seed_average(models, sim):
    runs = [scores(m, sim) for m in models]
    return {q: statistics.fmean(r[q] for r in runs) for q in runs[0]}


ed, cos = seed_average(args.ed_model, args.ed_sim), seed_average(args.cos_model, args.cos_sim)
queries = load_queries(args.dataset)
words = {q: len(queries[q].split()) for q in ed}
buckets = {"all": lambda w: True, "< 13 words": lambda w: w < 13, "13-20 words": lambda w: 13 <= w <= 20,
           "> 20 words": lambda w: w > 20}

rows = []
print("| queries | n | ED NDCG@10 | cosine NDCG@10 | ED - cosine | 95% interval of the difference |")
print("|---|---|---|---|---|---|")
for name, keep in buckets.items():
    qs = [q for q in ed if keep(words[q])]
    if len(qs) < 2:  # e.g. ArguAna has no query under 13 words
        continue
    diffs = [ed[q] - cos[q] for q in qs]
    mean = statistics.fmean(diffs)
    # Paired over queries: how much the difference would move with a different sample of questions.
    half = 1.96 * statistics.stdev(diffs) / len(diffs) ** 0.5
    rows.append({"queries": name, "n": len(qs), "ed": statistics.fmean(ed[q] for q in qs),
                 "cos": statistics.fmean(cos[q] for q in qs), "diff": mean, "ci95": [mean - half, mean + half]})
    r = rows[-1]
    print(f"| {name} | {r['n']:,} | {r['ed']:.5f} | {r['cos']:.5f} | {mean:+.5f} | {mean - half:+.4f} to {mean + half:+.4f} |")

label = args.name or "+".join(model_name(m) for m in args.ed_model)
out = folder / f"by_query_length__{label}.json"
out.write_text(json.dumps({"ed_models": args.ed_model, "ed_sim": args.ed_sim, "cos_models": args.cos_model,
                           "cos_sim": args.cos_sim, "rows": rows}, indent=2))
