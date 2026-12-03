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
    p = np.empty(n_q)
    for train, test in folds:
        train = train[target[train] != 0]
        p[test] = classifier().fit(x[train], target[train] > 0).predict_proba(x[test])[:, 1]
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
            "balanced_accuracy": balanced_accuracy_score(y, p[lab] > 0.5), "routing": routing(p > 0.5)}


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
