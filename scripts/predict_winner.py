"""Predict, from the SVD of a query's token cloud, whether energy distance or cosine
retrieves better for it, and test whether routing each query to the predicted method helps.

Labels come from the per-query NDCG@10 that ``evaluate.py`` saved on the full corpus:
1 if the ED model scores higher than the cosine model of the same seed, 0 if cosine does.
Ties (about 42% of queries) are left out of training. Two label sets:

- ``seed42``: the winner with the first pair of models.
- ``both-seeds-agree``: only queries whose winner is the same with both pairs.

Features come from ``svd_features.py`` for each ``--embed-model``, uncentred and centred:

- ``values``: [s1, s2] divided by sqrt(token count), so they do not just measure length
- ``values-raw``: [s1, s2] as they are
- ``vectors``: [v1, v2], 2 x 768 numbers
- ``values+vectors``: [s1, v1, s2, v2], values divided by sqrt(token count)
- ``length+values``: log token count, log word count and ``values``
- ``length`` (baseline, no SVD): log token count and log word count

Each is an L2-regularised logistic regression on standardised features, with the strength
chosen by an inner 5-fold cross-validation. Every query gets a prediction from a model that
did not see it (outer 5-fold split, the same split for every row). AUC and balanced accuracy
are measured on the labelled queries. Routing sends every query, ties included, to the
predicted method and is scored on both seeds' NDCG@10.

    uv run --group analysis python scripts/predict_winner.py
"""

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from edgpu.data import CACHE, ROOT, load_queries
from edgpu.encode import _cache_tag

parser = argparse.ArgumentParser()
parser.add_argument("--embed-model", nargs="+", default=["distilbert-base-uncased", "models/ed-lr2e-05-s100"],
                    help="models whose query vectors give the SVD features (run svd_features.py first)")
parser.add_argument("--max-seq-len", type=int, default=128)
parser.add_argument("--ed-model", nargs=2, default=["models/ed-lr2e-05-s100", "models/ed-lr2e-05-s100-seed43"],
                    help="ED models of the two seeds; only their folder names are used, to find results")
parser.add_argument("--cos-model", nargs=2, default=["models/cos-lr2e-05-s100", "models/cos-lr2e-05-s100-seed43"])
parser.add_argument("--seed-names", nargs=2, default=["seed42", "seed43"])
parser.add_argument("--folds", type=int, default=5)
parser.add_argument("--name", default="s100-L128", help="label for the output file")
args = parser.parse_args()
folder = ROOT / "results" / "full"


def per_query(model: str, sim: str) -> dict[str, float]:
    return json.loads((folder / Path(model).name / f"{sim}_per_query_ndcg10.json").read_text())


def load_features(model: str) -> dict:
    path = CACHE / "svd" / f"{_cache_tag(model)}__L{args.max_seq_len}.pt"
    if not path.exists():
        raise SystemExit(f"missing {path}: run scripts/svd_features.py --model {model} first")
    return torch.load(path)


features = {m: load_features(m) for m in args.embed_model}
query_ids = next(iter(features.values()))["query_ids"]
assert all(f["query_ids"] == query_ids for f in features.values())
n_q = len(query_ids)

# NDCG@10 per seed: ed[s], cos[s] are [Q]. winner: +1 ED, -1 cosine, 0 tie.
ed = np.array([[per_query(m, "ed")[q] for q in query_ids] for m in args.ed_model])
cos = np.array([[per_query(m, "cos")[q] for q in query_ids] for m in args.cos_model])
winner = np.where(np.abs(ed - cos) < 1e-12, 0, np.sign(ed - cos)).astype(int)
label_sets = {
    args.seed_names[0]: winner[0],
    "both-seeds-agree": np.where(winner[0] == winner[1], winner[0], 0),
}

# Shared features
n_tokens = next(iter(features.values()))["n_tokens"].double().numpy()
texts = load_queries()
n_words = np.array([len(texts[q].split()) for q in query_ids], dtype=float)
length = np.stack([np.log(n_tokens), np.log(n_words)], 1)


def feature_sets(svd: dict) -> dict[str, np.ndarray]:
    s = svd["values"][:, :2].numpy()
    v = svd["vectors"].numpy()
    s_norm = s / np.sqrt(n_tokens)[:, None]
    return {
        "values": s_norm,
        "values-raw": s,
        "vectors": v.reshape(n_q, -1),
        "values+vectors": np.concatenate([s_norm[:, :1], v[:, 0], s_norm[:, 1:], v[:, 1]], 1),
        "length+values": np.concatenate([length, s_norm], 1),
    }


folds = list(KFold(args.folds, shuffle=True, random_state=0).split(np.zeros(n_q)))


def classifier():
    return make_pipeline(StandardScaler(), LogisticRegressionCV(
        Cs=np.logspace(-4, 1, 6), cv=5, scoring="roc_auc", class_weight="balanced", max_iter=5000, n_jobs=-1))


def out_of_fold(x: np.ndarray, target: np.ndarray) -> np.ndarray:
    """P(ED wins) for every query, each from a model trained on the other folds' labelled queries."""
    p = np.empty(n_q)
    for train, test in folds:
        train = train[target[train] != 0]
        p[test] = classifier().fit(x[train], target[train] > 0).predict_proba(x[test])[:, 1]
    return p


def routing(choose_ed: np.ndarray) -> dict:
    """NDCG@10 when each query goes to ED if ``choose_ed``, else cosine, per seed."""
    out = {}
    for s, name in enumerate(args.seed_names):
        routed = np.where(choose_ed, ed[s], cos[s])
        best = ed[s] if ed[s].mean() >= cos[s].mean() else cos[s]
        diff = routed - best
        half = 1.96 * diff.std(ddof=1) / math.sqrt(n_q)
        out[name] = {"routed": routed.mean(), "routed_minus_best_single": diff.mean(),
                     "ci95": [diff.mean() - half, diff.mean() + half], "share_sent_to_ed": float(choose_ed.mean())}
    return out


def scores(target: np.ndarray, p: np.ndarray) -> dict:
    lab = target != 0
    y = target[lab] > 0
    return {"n_labelled": int(lab.sum()), "share_ed_wins": float(y.mean()), "auc": roc_auc_score(y, p[lab]),
            "balanced_accuracy": balanced_accuracy_score(y, p[lab] > 0.5), "routing": routing(p > 0.5)}


# Reference points: each method alone, a perfect router, and the other seed's winner as the prediction.
reference = {"single_and_oracle": {}, "other_seed_as_prediction": {}}
for s, name in enumerate(args.seed_names):
    reference["single_and_oracle"][name] = {"ed": ed[s].mean(), "cos": cos[s].mean(),
                                            "oracle": np.maximum(ed[s], cos[s]).mean()}
both = (winner[0] != 0) & (winner[1] != 0)
reference["other_seed_as_prediction"] = {
    "n_with_winner_in_both": int(both.sum()),
    "agreement": float((winner[0][both] == winner[1][both]).mean()),
    "balanced_accuracy": balanced_accuracy_score(winner[0][both] > 0, winner[1][both] > 0),
    # route seed s by the other seed's winner (ties there go to cosine)
    "routing": {name: routing(winner[1 - s] > 0)[name] for s, name in enumerate(args.seed_names)},
}

print("NDCG@10 on the full corpus:")
for name, r in reference["single_and_oracle"].items():
    print(f"  {name}: ED {r['ed']:.5f}, cosine {r['cos']:.5f}, perfect router {r['oracle']:.5f}")
o = reference["other_seed_as_prediction"]
print(f"Other seed's winner as the prediction: agreement {o['agreement']:.3f}, balanced accuracy "
      f"{o['balanced_accuracy']:.3f} on {o['n_with_winner_in_both']:,} queries; routing gain "
      + ", ".join(f"{k} {v['routed_minus_best_single']:+.4f}" for k, v in o["routing"].items()))
print()
print("| labels | query vectors | SVD | features | n features | AUC | balanced accuracy | "
      + " | ".join(f"routed - best single, {n}" for n in args.seed_names) + " |")
print("|---" * (7 + len(args.seed_names)) + "|")

rows = []


def run(labels: str, embed: str, variant: str, name: str, x: np.ndarray) -> None:
    start = time.perf_counter()
    r = scores(label_sets[labels], out_of_fold(x, label_sets[labels]))
    r.update(labels=labels, embed_model=embed, variant=variant, features=name, n_features=x.shape[1],
             seconds=time.perf_counter() - start)
    rows.append(r)
    routed = " | ".join(f"{v['routed_minus_best_single']:+.4f} ({v['ci95'][0]:+.4f} to {v['ci95'][1]:+.4f})"
                        for v in r["routing"].values())
    print(f"| {labels} | {Path(embed).name} | {variant} | {name} | {x.shape[1]} | {r['auc']:.3f} | "
          f"{r['balanced_accuracy']:.3f} | {routed} |", flush=True)


for labels in label_sets:
    run(labels, "-", "-", "length", length)
    for embed, f in features.items():
        for variant in ("uncentred", "centred"):
            for name, x in feature_sets(f[variant]).items():
                run(labels, embed, variant, name, x)

out = folder / f"winner_classifier__{args.name}.json"
out.write_text(json.dumps({
    "embed_models": args.embed_model, "ed_models": args.ed_model, "cos_models": args.cos_model,
    "max_seq_len": args.max_seq_len, "folds": args.folds, "reference": reference, "rows": rows,
}, indent=2, default=float))
print(f"\n-> {out}")
