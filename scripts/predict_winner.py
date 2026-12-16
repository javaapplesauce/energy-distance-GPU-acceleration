import argparse
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from edgpu.data import CACHE, ROOT, load_queries
from edgpu.encode import _cache_tag

parser = argparse.ArgumentParser()
parser.add_argument("--embed-model", nargs="+", default=["distilbert-base-uncased", "models/ed-lr2e-05-s100"])
parser.add_argument("--max-seq-len", type=int, default=128)
parser.add_argument("--ed-model", nargs=2, default=["models/ed-lr2e-05-s100", "models/ed-lr2e-05-s100-seed43"])
parser.add_argument("--cos-model", nargs=2, default=["models/cos-lr2e-05-s100", "models/cos-lr2e-05-s100-seed43"])
parser.add_argument("--seed-names", nargs=2, default=["seed42", "seed43"])
parser.add_argument("--folds", type=int, default=5)
parser.add_argument("--name", default="s100-L128")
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

ed = np.array([[per_query(m, "ed")[q] for q in query_ids] for m in args.ed_model])
cos = np.array([[per_query(m, "cos")[q] for q in query_ids] for m in args.cos_model])
winner = np.where(np.abs(ed - cos) < 1e-12, 0, np.sign(ed - cos)).astype(int)
label_sets = {
    args.seed_names[0]: winner[0],
    "both-seeds-agree": np.where(winner[0] == winner[1], winner[0], 0),
}

n_tokens = next(iter(features.values()))["n_tokens"].double().numpy()
texts = load_queries()
n_words = np.array([len(texts[q].split()) for q in query_ids], dtype=float)
length = np.stack([np.log(n_tokens), np.log(n_words)], 1)
baselines = {
    "length": length,
    "tokens": length[:, :1],
    "words": length[:, 1:],
    "tokens-per-word": length[:, :1] - length[:, 1:],
}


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
        "length+vectors": np.concatenate([length, v.reshape(n_q, -1)], 1),
    }


folds = list(KFold(args.folds, shuffle=True, random_state=0).split(np.zeros(n_q)))


def classifier():
    return make_pipeline(StandardScaler(), LogisticRegressionCV(
        Cs=np.logspace(-4, 1, 6), cv=5, scoring="roc_auc", class_weight="balanced", max_iter=5000, n_jobs=-1))


def out_of_fold(x: np.ndarray, target: np.ndarray) -> np.ndarray:
    p = np.empty(n_q)
    for train, test in folds:
        train = train[target[train] != 0]
        p[test] = classifier().fit(x[train], target[train] > 0).predict_proba(x[test])[:, 1]
    return p


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def out_of_fold_stacked(x: np.ndarray, extra: np.ndarray, target: np.ndarray) -> np.ndarray:
    p = np.empty(n_q)
    inner = StratifiedKFold(5, shuffle=True, random_state=0)
    for train, test in folds:
        train = train[target[train] != 0]
        y = target[train] > 0
        score_train = cross_val_predict(classifier(), x[train], y, cv=inner, method="predict_proba")[:, 1]
        score_test = classifier().fit(x[train], y).predict_proba(x[test])[:, 1]
        z_train = np.column_stack([logit(score_train), extra[train]])
        z_test = np.column_stack([logit(score_test), extra[test]])
        p[test] = classifier().fit(z_train, y).predict_proba(z_test)[:, 1]
    return p


def routing(choose_ed: np.ndarray) -> dict:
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
            "balanced_accuracy": balanced_accuracy_score(y, p[lab] > 0.5), "routing": routing(p > 0.5),
            "rank_corr_with_tokens_per_word": spearmanr(p, baselines["tokens-per-word"][:, 0]).statistic}


reference = {"single_and_oracle": {}, "other_seed_as_prediction": {}}
for s, name in enumerate(args.seed_names):
    reference["single_and_oracle"][name] = {"ed": ed[s].mean(), "cos": cos[s].mean(),
                                            "oracle": np.maximum(ed[s], cos[s]).mean()}
both = (winner[0] != 0) & (winner[1] != 0)
reference["other_seed_as_prediction"] = {
    "n_with_winner_in_both": int(both.sum()),
    "agreement": float((winner[0][both] == winner[1][both]).mean()),
    "balanced_accuracy": balanced_accuracy_score(winner[0][both] > 0, winner[1][both] > 0),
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
      "rank correlation with tokens per word | "
      + " | ".join(f"routed - best single, {n}" for n in args.seed_names) + " |")
print("|---" * (8 + len(args.seed_names)) + "|")

rows = []


def run(labels: str, embed: str, variant: str, name: str, x: np.ndarray, stack_with: np.ndarray | None = None) -> None:
    start = time.perf_counter()
    target = label_sets[labels]
    p = out_of_fold(x, target) if stack_with is None else out_of_fold_stacked(x, stack_with, target)
    r = scores(target, p)
    n_features = x.shape[1] + (0 if stack_with is None else stack_with.shape[1])
    r.update(labels=labels, embed_model=embed, variant=variant, features=name, n_features=n_features,
             seconds=time.perf_counter() - start)
    rows.append(r)
    routed = " | ".join(f"{v['routed_minus_best_single']:+.4f} ({v['ci95'][0]:+.4f} to {v['ci95'][1]:+.4f})"
                        for v in r["routing"].values())
    print(f"| {labels} | {Path(embed).name} | {variant} | {name} | {n_features} | {r['auc']:.3f} | "
          f"{r['balanced_accuracy']:.3f} | {r['rank_corr_with_tokens_per_word']:+.2f} | {routed} |", flush=True)


for labels in label_sets:
    for name, x in baselines.items():
        run(labels, "-", "-", name, x)
    for embed, f in features.items():
        for variant in ("uncentred", "centred"):
            sets = feature_sets(f[variant])
            for name, x in sets.items():
                run(labels, embed, variant, name, x)
            run(labels, embed, variant, "length+vectors-stacked", sets["vectors"], stack_with=length)

out = folder / f"winner_classifier__{args.name}.json"
out.write_text(json.dumps({
    "embed_models": args.embed_model, "ed_models": args.ed_model, "cos_models": args.cos_model,
    "max_seq_len": args.max_seq_len, "folds": args.folds, "reference": reference, "rows": rows,
}, indent=2, default=float))
print(f"\n-> {out}")
