"""Stage 0 of the component analysis (``docs/next_steps.md`` section 4): who is an ED winner,
who is a cosine winner, and how repeatable is that?

For one loss scale it counts winners in every matched pair and in every same-method (null)
pair, builds the pooled and consistent labels, and measures how well labels from different
models agree. Reads saved per-question outcomes only; no GPU.

    uv run python scripts/winner_labels.py --scale 100                 # test questions
    uv run python scripts/winner_labels.py --scale 100 --queries dev   # held-out dev questions
    uv run python scripts/winner_labels.py --queries fever-test        # FEVER, out of domain, the two 128-token pairs
"""

import argparse
import itertools
import json

import numpy as np
from scipy import stats

from edgpu import components as C
from edgpu.data import load_qrels, query_set
from edgpu.encode import embed_queries

parser = argparse.ArgumentParser()
parser.add_argument("--scale", type=int, default=100, choices=[100, 20])
parser.add_argument("--queries", default="test", choices=["test", "dev", "fever-test"])
args = parser.parse_args()

fever = args.queries == "fever-test"
if fever:  # only the 128-token scale-100 models were evaluated on FEVER
    matched, null_pairs, prefix = C.SCALE100[:2], C.SEEDS100[:2], "L128-"
elif args.scale == 100:
    matched, null_pairs, prefix = C.SCALE100, (*C.SEEDS100, "cos128-gpus"), ""
else:
    matched, null_pairs, prefix = C.SCALE20, C.SEEDS20, "x20-"
label_names = [n for n, lab in C.LABELS.items() if all(p in matched or p in null_pairs for _, p in lab.terms)
               and (fever or len(lab.terms) != 2 or "half" in n or args.scale == 20)]  # two-pair 128-token labels are FEVER's
query_ids = sorted(load_qrels("test", "fever")) if fever else query_set(args.queries)[0]
n = len(query_ids)


def auc(score: np.ndarray, positive: np.ndarray) -> float:
    return float(stats.mannwhitneyu(score[positive], score[~positive]).statistic / (positive.sum() * (~positive).sum()))


def pair_summary(pair: str, outcome: str) -> dict:
    d = C.pair_delta(pair, query_ids, args.queries, outcome)
    a, b = (C.RUNS[r].model for r in C.PAIRS[pair])
    w = C.winners(d)
    return {"a": a, "b": b, "a_wins": int((w > 0).sum()), "b_wins": int((w < 0).sum()), "ties": int((w == 0).sum()),
            "mean_delta": float(d.mean()), "sd_delta": float(d.std())}


def between(pairs, outcome: str) -> list[dict]:
    rows = []
    for x, y in itertools.combinations(pairs, 2):
        dx, dy = (C.pair_delta(p, query_ids, args.queries, outcome) for p in (x, y))
        shared = sorted(set(C.PAIRS[x]) & set(C.PAIRS[y]))  # a model in both pairs makes them agree by construction
        rows.append({"x": x, "y": y, "shared_models": shared, **C.agreement(C.winners(dx), C.winners(dy)),
                     "pearson": float(stats.pearsonr(dx, dy)[0]), "spearman": float(stats.spearmanr(dx, dy)[0])})
    return rows


def repeatability(outcome: str) -> dict:
    lab = lambda name: C.label(name, query_ids, args.queries, outcome)
    real = between(matched, outcome)
    null = [r for r in between(null_pairs, outcome) if not r["shared_models"]]
    out = {"between_matched_pairs": real, "between_null_pairs_without_shared_models": null,
           "mean_same_matched": float(np.mean([r["same"] for r in real])),
           "mean_same_null": float(np.mean([r["same"] for r in null])) if null else None}
    out["ceiling_one_pair"] = C.ceiling(out["mean_same_matched"])
    if args.scale == 100 and not fever:
        halves = C.agreement(lab("half-A"), lab("half-B"))
        null_halves = C.agreement(lab("null-seeds-half-A"), lab("null-seeds-half-B"))
        d_a, d_b = (C.label_deltas(h, query_ids, args.queries, outcome).mean(0) for h in ("half-A", "half-B"))
        w_a, w_b = C.winners(d_a), C.winners(d_b)
        out.update(split_half=halves, split_half_null=null_halves, ceiling_half_label=C.ceiling(halves["same"]),
                   # How well one half of the models predicts the other half's winner on the same questions.
                   auc_half_A_delta_predicts_half_B_winner=auc(d_a[w_b != 0], w_b[w_b != 0] > 0),
                   auc_half_B_delta_predicts_half_A_winner=auc(d_b[w_a != 0], w_a[w_a != 0] > 0))
        d = C.label_deltas("pooled", query_ids, args.queries, outcome)
        wins, losses = (d > C.TIE).sum(0), (d < -C.TIE).sum(0)
        share_a, share_b = (d > C.TIE).mean(1), (d < -C.TIE).mean(1)
        out["wins_in_k_of_4_pairs"] = {"ed": [int((wins == k).sum()) for k in range(5)],
                                       "cos": [int((losses == k).sum()) for k in range(5)],
                                       "ed_all_4_expected_if_unrelated": float(n * share_a.prod()),
                                       "cos_all_4_expected_if_unrelated": float(n * share_b.prod())}
    return out


def label_summary(name: str, outcome: str, cov: dict) -> dict:
    w = C.label(name, query_ids, args.queries, outcome)
    keep = w != 0
    row = {"null": C.LABELS[name].null, "consistent": C.LABELS[name].consistent,
           "terms": [[s, p] for s, p in C.LABELS[name].terms],
           "a_wins": int((w > 0).sum()), "b_wins": int((w < 0).sum()), "left_out": int((w == 0).sum())}
    for key, values in cov.items():  # can length alone tell the two groups apart?
        row[f"auc_{key}"] = auc(values[keep], w[keep] > 0)
    return row


_, cloud = embed_queries(C.BASE, args.queries)  # token counts; the vectors are not used here
cov = C.covariates(query_ids, cloud.lengths.numpy(), "fever" if fever else "hotpotqa")
have_ranks = not fever and all((C._OUTCOME_DIRS[args.queries][1] / C.RUNS[r].model / f"{C.RUNS[r].sim}_gold_ranks.json").exists()
                 for p in (*matched, *null_pairs) for r in C.PAIRS[p])
result = {"scale": args.scale, "queries": args.queries, "n_questions": n, "matched_pairs": list(matched),
          "null_pairs": list(null_pairs), "outcomes": {}}
for outcome in ["ndcg10"] + (["log2rank"] if have_ranks else []):
    result["outcomes"][outcome] = {
        "pairs": {p: pair_summary(p, outcome) for p in (*matched, *null_pairs)},
        "labels": {name: label_summary(name, outcome, cov) for name in label_names},
        "repeatability": repeatability(outcome),
    }
if have_ranks:  # do the two outcomes name the same winner where NDCG@10 is not tied?
    pooled = prefix + "pooled"
    result["ndcg10_against_log2rank"] = C.agreement(C.label(pooled, query_ids, args.queries, "ndcg10"),
                                                    C.label(pooled, query_ids, args.queries, "log2rank"))
if args.queries == "test" and have_ranks:
    # The rank pass rescored every model; its NDCG@10 must equal the stored one that the labels use.
    check = {}
    for run in sorted({r for p in (*matched, *null_pairs) for r in C.PAIRS[p]}):
        r = C.RUNS[run]
        stored = C.outcomes(run, "test")
        again = json.loads((C.RESULTS / "full" / r.model / f"{r.sim}_per_query_ndcg10.json").read_text())
        check[r.model] = {"questions_differing": sum(abs(stored[q] - again[q]) > C.TIE for q in query_ids),
                          "mean_stored": float(np.mean([stored[q] for q in query_ids])),
                          "mean_rescored": float(np.mean([again[q] for q in query_ids]))}
    result["rescored_equals_stored"] = check
result["per_question"] = {
    "query_ids": query_ids, "n_tokens": cov["n_tokens"].astype(int).tolist(), "n_words": cov["n_words"].astype(int).tolist(),
    "pair_delta_ndcg10": {p: C.pair_delta(p, query_ids, args.queries).tolist() for p in (*matched, *null_pairs)},
    "labels_ndcg10": {name: C.label(name, query_ids, args.queries).tolist() for name in label_names},
}

name = "fever" if fever else f"scale{args.scale}" + ("" if args.queries == "test" else f"-{args.queries}")
out = C.RESULTS / f"labels__{name}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result))

o = result["outcomes"]["ndcg10"]
print(f"{n:,} {args.queries} questions, loss scale {args.scale}, NDCG@10 on the full corpus")
print("| pair | a wins | b wins | ties | mean difference |\n|---|---|---|---|---|")
for p, r in o["pairs"].items():
    print(f"| {p} | {r['a_wins']:,} ({r['a_wins'] / n:.1%}) | {r['b_wins']:,} ({r['b_wins'] / n:.1%}) | "
          f"{r['ties']:,} ({r['ties'] / n:.1%}) | {r['mean_delta']:+.4f} |")
print("| label | a wins | b wins | left out | AUC of token count |\n|---|---|---|---|---|")
for name_, r in o["labels"].items():
    print(f"| {name_} | {r['a_wins']:,} | {r['b_wins']:,} | {r['left_out']:,} | {r['auc_n_tokens']:.3f} |")
rep = o["repeatability"]
null_same = "n/a" if rep["mean_same_null"] is None else f"{rep['mean_same_null']:.1%}"
print(f"same winner in two matched pairs: {rep['mean_same_matched']:.1%} (null pairs: {null_same}); "
      f"ceiling against one pair's label {rep['ceiling_one_pair']:.1%}")
if "split_half" in rep:
    print(f"split half: same winner {rep['split_half']['same']:.1%}, kappa {rep['split_half']['kappa']:+.3f} "
          f"(null {rep['split_half_null']['same']:.1%}, {rep['split_half_null']['kappa']:+.3f})")
print(f"written to {out.relative_to(C.ROOT)}")
