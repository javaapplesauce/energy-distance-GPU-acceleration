"""Controls added after the stage-3 confirmation of the component analysis (``docs/next_steps.md``
section 4). Not part of the pre-set test: nothing here changes the frozen file, its verdicts or
the method. It asks whether what was confirmed on the dev questions is specific to ED against
cosine, or something any two training runs disagree on.

For the frozen classifier and the reported features, on the held-out dev questions:

* every same-method null label (single pairs, pooled, halves) and 200 label shuffles, through
  the same calls as the real label;
* ED models against cosine models they were never paired with (other seed, the TITAN V run);
* each model's per-question NDCG@10, centred on the mean over models, against the classifier;
* the reported features with the plain question properties regressed out.

    uv run --group analysis python scripts/component_controls.py --name scale100__base
"""

import argparse
import itertools
import json

import numpy as np
import torch

from edgpu import components as C
from edgpu.selection import predict, univariate
from edgpu.selection.criteria import differences, pattern_agreement

parser = argparse.ArgumentParser()
parser.add_argument("--name", default="scale100__base")
parser.add_argument("--shuffles", type=int, default=200)
args = parser.parse_args()

frozen = json.loads((C.RESULTS / f"frozen__{args.name}.json").read_text())
queries, real = frozen["confirmation_questions"], frozen["real_label"]
matrices = []
for run, s in frozen["z_stats"].items():
    saved = (torch.tensor(s["mu"], dtype=torch.float64), torch.tensor(s["sd"], dtype=torch.float64))
    ids, matrix, _, _ = C.features(run, queries, saved, special=frozen["variant"] != "no-special")
    matrices.append(matrix)
x = np.mean(matrices, 0, dtype=np.float64)
score = predict.score(frozen["classifiers"]["primary"], x.astype(np.float32))
profile = np.array(frozen["profile_d_test"])
reported = [e["index"] for e in frozen["reported_features"]]
props, prop_names = C.question_properties(queries)
x_resid = univariate.residualise(x, props)
pairs = frozen["pairs"]
models_in_pairs = {r for p in pairs for r in C.PAIRS[p]}


def evaluate(w: np.ndarray) -> dict:
    keep = w != 0
    y = w[keep] > 0
    d, t, _ = differences(x[keep], y)
    d_resid, t_resid, _ = differences(x_resid[keep], y)
    return {"n": int(keep.sum()), "auc": predict.auc(score[keep], y),
            "pattern_r": float(np.corrcoef(profile, d)[0, 1]),
            "reported": {frozen["feature_names"][k]: {"d": float(d[k]), "t": float(t[k]), "d_properties_regressed_out": float(d_resid[k]),
                                                       "t_properties_regressed_out": float(t_resid[k])} for k in reported}}


# Same-method labels at this loss scale: every null whose pairs use only this setting's models.
nulls = [n for n, lab in C.LABELS.items() if lab.null and all(r in models_in_pairs or r.endswith("titan")
                                                                 for _, p in lab.terms for r in C.PAIRS[p])]
result = {"name": args.name, "queries": queries, "n_questions": len(ids), "note": "after the confirmation; not part of the pre-set test",
          "labels": {lab: evaluate(C.label(lab, ids, queries)) for lab in [real, *pairs, *nulls]}}
w_real = C.label(real, ids, queries)
result["pattern_real_against_shuffles"] = pattern_agreement(x[w_real != 0], w_real[w_real != 0] > 0, profile, 1000)

rng = np.random.default_rng(0)
shuffled = [evaluate(rng.permutation(w_real)) for _ in range(args.shuffles)]
result["shuffles"] = {"n": args.shuffles, "auc": [s["auc"] for s in shuffled], "pattern_r": [s["pattern_r"] for s in shuffled],
                      "auc_95th": float(np.percentile([s["auc"] for s in shuffled], 95)),
                      "auc_max": float(max(s["auc"] for s in shuffled)),
                      "pattern_r_95th": float(np.percentile([s["pattern_r"] for s in shuffled], 95))}

# ED models against cosine models of this setting that they were not paired with.
ed_runs = sorted(r for r in models_in_pairs if C.RUNS[r].sim == "ed")
cos_runs = sorted(r for r in models_in_pairs if C.RUNS[r].sim == "cos")
if any(r.startswith("cos128") for r in cos_runs):
    cos_runs.append("cos128-s42-titan")
paired = {C.PAIRS[p] for p in pairs}
outcome = {r: C.outcomes(r, queries) for r in ed_runs + cos_runs}
result["unpaired"] = {}
for e, c in itertools.product(ed_runs, cos_runs):
    if (e, c) in paired or C.RUNS[e].max_seq_len != C.RUNS[c].max_seq_len:
        continue
    delta = np.array([outcome[e][q] - outcome[c][q] for q in ids])
    result["unpaired"][f"{e} vs {c}"] = evaluate(C.winners(delta))

# Each model's NDCG@10 relative to the mean of all models, against the classifier's score.
table = np.array([[outcome[r][q] for q in ids] for r in ed_runs + cos_runs])
centred = table - table.mean(0)
result["per_model"] = {r: {"sim": C.RUNS[r].sim, "corr_with_score": float(np.corrcoef(score, centred[i])[0, 1])}
                       for i, r in enumerate(ed_runs + cos_runs)}

out = C.RESULTS / f"controls__{args.name}.json"
out.write_text(json.dumps(result, indent=1))
r = result["labels"][real]
print(f"{real}: AUC {r['auc']:.3f}, pattern r {r['pattern_r']:+.3f} | shuffles: AUC 95th {result['shuffles']['auc_95th']:.3f}, "
      f"max {result['shuffles']['auc_max']:.3f}; pattern 95th {result['shuffles']['pattern_r_95th']:.3f}")
for lab in [*pairs, *nulls]:
    v = result["labels"][lab]
    print(f"  {lab:24s} n {v['n']:5d} AUC {v['auc']:.3f} pattern r {v['pattern_r']:+.3f} | "
          + " ".join(f"{f} d {s['d']:+.3f} (props out {s['d_properties_regressed_out']:+.3f})" for f, s in v["reported"].items()))
for k, v in result["unpaired"].items():
    print(f"  unpaired {k:40s} AUC {v['auc']:.3f} pattern r {v['pattern_r']:+.3f}")
print("  per model:", {k: f"{v['sim']} {v['corr_with_score']:+.3f}" for k, v in result["per_model"].items()})
print(f"written to {out.relative_to(C.ROOT)}")
