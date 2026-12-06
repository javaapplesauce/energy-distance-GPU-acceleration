"""Stage 3 of the component analysis (``docs/next_steps.md`` section 4): one confirmation on
questions that were never looked at.

Reads the frozen file written by ``component_selection.py --freeze`` (z-statistics, lists of
features, the pattern of differences, classifiers, plain question properties) and evaluates it
on the 4,358 held-out dev questions, scored against the full corpus by the same models.
Nothing is fitted here. It runs once: it refuses to overwrite its output.

    uv run --group analysis python scripts/component_confirmation.py --name scale100__base
"""

import argparse
import hashlib
import json
import time

import numpy as np
import torch
from scipy import stats

from edgpu import components as C
from edgpu.selection import predict
from edgpu.selection.criteria import differences, pattern_agreement

parser = argparse.ArgumentParser()
parser.add_argument("--name", default="scale100__base")
parser.add_argument("--shuffles", type=int, default=1000)
args = parser.parse_args()

frozen_path, out = C.RESULTS / f"frozen__{args.name}.json", C.RESULTS / f"confirmation__{args.name}.json"
if out.exists():
    parser.error(f"{out.name} exists: the confirmation is run once")
frozen_bytes = frozen_path.read_bytes()
frozen = json.loads(frozen_bytes)
queries = frozen["confirmation_questions"]

# Features of the new questions, z-scored with the statistics saved from the test questions.
matrices = []
for run, s in frozen["z_stats"].items():
    saved = (torch.tensor(s["mu"], dtype=torch.float64), torch.tensor(s["sd"], dtype=torch.float64))
    ids, matrix, n_tokens, _ = C.features(run, queries, saved, special=frozen["variant"] != "no-special")
    matrices.append(matrix)
x = np.mean(matrices, 0, dtype=np.float64)
props, prop_names = C.question_properties(queries)
assert prop_names == frozen["properties"]["names"]
real = frozen["real_label"]
labels = [real, *frozen["pairs"], *frozen["nulls"], *(e for e in frozen["extra"] if e == "consistent")]
w = {lab: C.label(lab, ids, queries) for lab in labels}
profile_test = np.array(frozen["profile_d_test"])
top = np.argsort(-np.abs(profile_test))


def auc(score: np.ndarray, positive: np.ndarray) -> dict:
    low, high = predict.auc_interval(score, positive)
    return {"auc": predict.auc(score, positive), "ci95": [low, high], "n": int(len(score))}


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]), 1)
    return adjusted


def feature_list(entries: list[dict], d: np.ndarray, t: np.ndarray, dof: np.ndarray, rows: bool = True) -> dict:
    """Does each listed feature differ on the new questions in the direction it did on test?"""
    if not entries:
        return {"n": 0}
    k = np.array([e["index"] for e in entries])
    sign = np.sign([e["d_test"] for e in entries])
    p_one = stats.t.sf(sign * t[k], dof[k])  # one-sided, in the direction seen on the test questions
    adjusted = holm(p_one)
    table = [{"feature": e["feature"], "d_test": e["d_test"], "d_new": float(d[i]), "same_sign": bool(s * d[i] > 0),
              "p_one_sided": float(p), "p_holm": float(a)} for e, i, s, p, a in zip(entries, k, sign, p_one, adjusted)]
    return {"n": len(table), "same_sign": int(sum(r["same_sign"] for r in table)), "confirmed_holm": int((adjusted < 0.05).sum()),
            "passing_benjamini_hochberg_5pct": int(C.benjamini_hochberg(p_one).sum()),
            "p_one_sided_below_5pct": int((p_one < 0.05).sum()), **({"features": table} if rows else {})}


def evaluate(lab: str, keep: np.ndarray) -> dict:
    y = w[lab][keep] > 0
    d, t, dof = differences(x[keep], y)
    row = {"null": C.LABELS[lab].null, "a_wins": int(y.sum()), "b_wins": int((~y).sum()),
           "classifiers": {c: auc(predict.score(model, x[keep].astype(np.float32)), y)
                           for c, model in frozen["classifiers"].items()},
           "property_classifier": auc(predict.score(frozen["properties"]["classifier"], props[keep].astype(np.float32)), y),
           "properties": {name: auc(props[keep][:, j], y) for j, name in enumerate(prop_names)}}
    # The pattern as a whole: do the differences here line up with those on test?
    top_same = lambda n: float(np.mean(np.sign(d[top[:n]]) == np.sign(profile_test[top[:n]])))
    row["pattern"] = {**pattern_agreement(x[keep], y, profile_test, args.shuffles),
                      "top_by_abs_d_test_same_sign": {str(n): top_same(n) for n in (20, 50, 100, 500)}}
    row["reported_features"] = feature_list(frozen["reported_features"], d, t, dof)
    row["candidate_features_univariate_only"] = feature_list(frozen["candidate_features_univariate_only"], d, t, dof)
    row["features_passing_bh_welch_on_test"] = feature_list(frozen["features_passing_bh_welch"], d, t, dof, rows=False)
    return row


result = {"name": args.name, "frozen_sha256": hashlib.sha256(frozen_bytes).hexdigest(), "frozen_at": frozen["frozen_at"],
          "confirmed_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "questions": queries, "n_questions": len(ids),
          "labels": {lab: evaluate(lab, w[lab] != 0) for lab in labels}}

# Secondary: the test questions are all "hard" in the original release, the dev questions are a
# mix of easy, medium and hard. The same numbers within each level, for the real label.
if queries == "dev":
    from edgpu.interpret import token_table

    level = token_table(queries)[1]["level"].to_numpy()
    result["level_mix"] = {v: int((level == v).sum()) for v in sorted(set(level))}
    result["by_level"] = {v: evaluate(real, (w[real] != 0) & (level == v)) for v in sorted(set(level))}

primary = result["labels"][real]
wanted = [p for p in frozen["properties"]["test"]
          if p["selected_on_test"] and p["same_sign_in_every_pair"] and not p["null_hits"]]


def held(p: dict) -> bool:
    """The new AUC is on the same side of 0.5 as on test, with an interval that excludes 0.5."""
    low, high = primary["properties"][p["property"]]["ci95"]
    return low > 0.5 if p["auc_test"] > 0.5 else high < 0.5


confirmed = [p["property"] for p in wanted if held(p)]
result["verdict"] = {
    "primary_classifier_confirmed": primary["classifiers"]["primary"]["ci95"][0] > 0.5,
    "pattern_confirmed": primary["pattern"]["r"] > primary["pattern"]["shuffle_95th_percentile"],
    "reported_features_confirmed": f"{primary['reported_features'].get('confirmed_holm', 0)} of {primary['reported_features']['n']}",
    "candidate_features_confirmed": f"{primary['candidate_features_univariate_only'].get('confirmed_holm', 0)} of "
                                    f"{primary['candidate_features_univariate_only']['n']}",
    "property_classifier_confirmed": primary["property_classifier"]["ci95"][0] > 0.5,
    "properties_confirmed": f"{len(confirmed)} of {len(wanted)}", "properties_confirmed_names": confirmed,
    "properties_not_confirmed_names": [p["property"] for p in wanted if p["property"] not in confirmed],
}
out.write_text(json.dumps(result, indent=1))
print(json.dumps(result["verdict"], indent=1))
for lab, row in result["labels"].items():
    c, pc = row["classifiers"]["primary"], row["property_classifier"]
    print(f"{lab:22s} n {c['n']:5d} | primary AUC {c['auc']:.3f} ({c['ci95'][0]:.3f} to {c['ci95'][1]:.3f}) | "
          f"properties AUC {pc['auc']:.3f} ({pc['ci95'][0]:.3f} to {pc['ci95'][1]:.3f}) | "
          f"pattern r {row['pattern']['r']:+.3f} (shuffle 95th pct {row['pattern']['shuffle_95th_percentile']:.3f})")
print(f"written to {out.relative_to(C.ROOT)}")
