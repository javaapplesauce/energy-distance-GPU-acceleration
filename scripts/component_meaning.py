import argparse
import json

import numpy as np
import torch
from scipy import stats

from edgpu import components as C
from edgpu import interpret as I

PRE_NAMED = ("entity", "entity:PERSON", "capitalised", "pos:PROPN", "continuation piece", "rare word piece")
TOP_SHARE = 0.05
N_RANDOM = 200

parser = argparse.ArgumentParser()
parser.add_argument("--name", default="scale100__base")
parser.add_argument("--threads", type=int, default=8)
args = parser.parse_args()
torch.set_num_threads(args.threads)

frozen = json.loads((C.RESULTS / f"frozen__{args.name}.json").read_text())
(encoder,) = frozen["encoder_runs"]
probes = json.loads((C.RESULTS / f"probes__{encoder}__all-columns-no-special.json").read_text())
group = len(frozen["feature_names"]) // len(C.SUMMARIES)
d_mean = np.array(frozen["profile_d_test"][:group])


def best_strength(description: list[dict]) -> np.ndarray:
    return np.abs(np.array([t["held_out_auc"] for t in description]) - 0.5)


def property_auc(table: dict, name: str) -> np.ndarray:
    return np.array(table["auc"])[:, table["yes_no"].index(name)]


column_strength = best_strength(probes["description"])
cut = np.quantile(column_strength, 1 - TOP_SHARE)
lists = {"reported": frozen["reported_features"], "candidates (univariate family only)": frozen["candidate_features_univariate_only"]}
result = {"name": args.name, "encoder": encoder, "special_tokens": False, "criteria": {
    "column": f"held-out |AUC - 0.5| of the best rule in the top {TOP_SHARE:.0%} of all {group} columns (cut {cut:.4f})",
    "set": "Mann-Whitney over columns of |AUC - 0.5| on each pre-named property, the set against the other columns",
    "direction": f"percentile among {N_RANDOM} random directions in the z-scored space"}, "columns": {}}
for title, entries in lists.items():
    cols = sorted({e["index"] % group for e in entries})
    if not cols:
        result["columns"][title] = {"n": 0}
        continue
    inside = np.isin(np.arange(group), cols)
    per_column = [{"column": j, "rule": probes["description"][j]["rule"], "held_out_auc": probes["description"][j]["held_out_auc"],
                   "share_of_columns_stronger": float((column_strength > column_strength[j]).mean()),
                   "specific": bool(column_strength[j] >= cut), "d_mean_feature_test": float(d_mean[j])} for j in cols]
    sets = {}
    for prop in PRE_NAMED:
        a = property_auc(probes, prop)
        strength = np.abs(a - 0.5)
        mw = stats.mannwhitneyu(strength[inside], strength[~inside], alternative="two-sided")
        agree = np.sign(a[inside] - 0.5) == np.sign(d_mean[inside])
        sets[prop] = {"median_abs_auc_minus_half_set": float(np.median(strength[inside])),
                      "median_abs_auc_minus_half_rest": float(np.median(strength[~inside])),
                      "auc_set_vs_rest": float(mw.statistic / (inside.sum() * (~inside).sum())), "p": float(mw.pvalue),
                      "share_sign_agrees_with_ed_winners": float(agree.mean()),
                      "r_over_all_columns_auc_with_d": float(np.corrcoef(a - 0.5, d_mean)[0, 1])}
    result["columns"][title] = {"n": len(cols), "n_specific": int(sum(c["specific"] for c in per_column)),
                                "expected_specific_if_arbitrary": TOP_SHARE * len(cols), "per_column": per_column,
                                "pre_named_properties": sets}


tokens = I.load_tokens(encoder, special=False)
sd_frozen = torch.tensor(frozen["z_stats"][encoder]["sd"], dtype=torch.float64)
to_tokens_z = tokens.stats[1] / sd_frozen
model = frozen["classifiers"]["all-columns"]
weights = np.zeros(group)
for f, c, s in zip(model["features"], model["coef"], model["sd"]):
    if f < group:
        weights[f] = c / s
named = {"classifier (mean features)": torch.tensor(weights), "pattern of differences (mean features)": torch.tensor(d_mean)}
rng = np.random.default_rng(0)
random_dirs = torch.tensor(rng.normal(size=(group, N_RANDOM)))
basis = torch.cat([torch.stack(list(named.values()), 1) * to_tokens_z[:, None], random_dirs], 1)
table = I.probe_all(tokens, basis, n_jobs=args.threads)
strength = best_strength(table["description"])
directions = {}
for i, title in enumerate(named):
    row = {"rule": table["description"][i]["rule"], "held_out_auc": table["description"][i]["held_out_auc"],
           "held_out_variance_explained": table["description"][i]["held_out_variance_explained"],
           "share_of_random_as_strong": float((strength[len(named):] >= strength[i]).mean()), "properties": {}}
    for prop in PRE_NAMED:
        a = property_auc(table, prop)
        row["properties"][prop] = {"auc": float(a[i]),
                                   "share_of_random_as_far_from_half": float((np.abs(a[len(named):] - 0.5) >= abs(a[i] - 0.5)).mean())}
    rho = np.array(table["spearman"])[:, table["continuous"].index("rarity")]
    row["properties"]["rarity (Spearman)"] = {"rho": float(rho[i]),
                                              "share_of_random_as_far_from_zero": float((np.abs(rho[len(named):]) >= abs(rho[i])).mean())}
    row["specific"] = row["share_of_random_as_strong"] <= TOP_SHARE
    directions[title] = row
result["directions"] = directions
result["random_directions"] = {"n": N_RANDOM, "best_rule_abs_auc_minus_half_quantiles":
                               np.quantile(strength[len(named):], [0.05, 0.5, 0.95]).tolist()}
(C.RESULTS / "cards").mkdir(exist_ok=True)
card_names = {"classifier (mean features)": "classifier-direction", "pattern of differences (mean features)": "difference-pattern"}
(C.RESULTS / "cards" / f"directions__{args.name}.json").write_text(json.dumps(
    {card_names[title]: (v * to_tokens_z).tolist() for title, v in named.items()}))
out = C.RESULTS / f"meaning__{args.name}.json"
out.write_text(json.dumps(result, indent=1))
print(json.dumps({t: {k: v for k, v in r.items() if k != "per_column"} for t, r in result["columns"].items()}, indent=1)[:3000])
print(json.dumps(directions, indent=1))
print(f"written to {out.relative_to(C.ROOT)}")
