"""Stage 2 of the component analysis (``docs/next_steps.md`` section 4): which columns separate
ED winners from cosine winners, with controls.

Three families of selection methods run on the real label and, through the same calls, on
null labels. A feature (one summary of one column) is reported only if at least two families
select it, its difference has the same sign in every matched pair, no method selects it for
a null label, and it survives regressing out the token count. Separately, nested
cross-validation measures how predictable the winner is. Two positive controls show the
methods can find an effect that is there. ``--freeze`` writes the file that stage 3
(``component_confirmation.py``) evaluates once on the dev questions.

    uv run --group analysis python scripts/component_selection.py --setting scale100 --freeze
    uv run --group analysis python scripts/component_selection.py --setting scale100 --encoder ed --light
    uv run --group analysis python scripts/component_selection.py --setting scale20

Finished pieces are kept under ``cache/components/selection/<name>/``, so an interrupted run
resumes; delete that folder after changing a method.
"""

import argparse
import json
import pickle
import time

import numpy as np
from scipy import stats

from edgpu import components as C
from edgpu.data import CACHE
from edgpu.selection import univariate
from edgpu.selection.criteria import columns, funnel, pattern_agreement

# What a run compares: the real label, its matched pairs, the null labels, and the pairs of
# labels used to train on one set of models and test on other questions with another set.
SETTINGS = {
    "scale100": dict(
        queries="test", real="pooled", pairs=C.SCALE100, extra=("consistent", "half-A", "half-B", "flip-length"),
        nulls=("null-seeds-pooled", "null-flip-seed", "null-flip-cross", "null-cos128-seeds", "null-ed128-seeds",
               "null-cos128-gpus", "null-cos512-seeds", "null-ed512-seeds"),
        cross=(("half-A", "half-B"), ("half-B", "half-A"), ("null-seeds-half-A", "null-seeds-half-B"))),
    "scale20": dict(
        queries="test", real="x20-pooled", pairs=C.SCALE20, extra=(),
        nulls=("x20-null-seeds-pooled", "x20-null-flip-seed", "null-cos512x20-seeds", "null-ed512x20-seeds"),
        cross=(C.SCALE20, C.SCALE20[::-1])),
    "fever": dict(
        queries="fever-test", real="L128-pooled", pairs=C.SCALE100[:2], extra=(),
        nulls=("L128-null-seeds-pooled", "L128-null-flip-seed", "null-cos128-seeds", "null-ed128-seeds"),
        cross=(C.SCALE100[:2], C.SCALE100[1::-1])),
}
KS = (1, 2, 5, 10, 20, 50, None)
SHUFFLES_CV = 20  # shuffled-label runs of the nested cross-validation, the reference band for its AUCs

parser = argparse.ArgumentParser()
parser.add_argument("--setting", default="scale100", choices=list(SETTINGS))
parser.add_argument("--encoder", default="base", choices=["base", "ed", "cos"],
                    help="whose token vectors: untrained DistilBERT, or the mean over the pairs' ED or cosine models")
parser.add_argument("--variant", default="default", choices=["default", "no-special", "per-question", "train-stats"],
                    help="z-transform variant: without [CLS]/[SEP], questions weighted equally, statistics from the training questions")
parser.add_argument("--basis", default=None, help="pca:<r> or ica:<r>: rotated axes instead of the 768 columns")
parser.add_argument("--light", action="store_true",
                    help="robustness run: sparse and tree families only on the real label and two pooled nulls, no positive controls")
parser.add_argument("--freeze", action="store_true", help="write the frozen file for the dev confirmation")
parser.add_argument("--skip", nargs="*", default=[], choices=["sparse", "trees", "predict", "planted"],
                    help="leave parts out (for a first look; a frozen run needs them all)")
parser.add_argument("--jobs", type=int, default=24)
args = parser.parse_args()

setting = SETTINGS[args.setting]
queries, real = setting["queries"], setting["real"]
name = "__".join([args.setting, args.encoder] + [v for v in (args.variant, args.basis) if v not in ("default", None)])
name = name.replace(":", "")
memo_dir = CACHE / "components" / "selection" / name
memo_dir.mkdir(parents=True, exist_ok=True)
frozen_path = C.RESULTS / f"frozen__{name}.json"
if args.freeze and (args.skip or args.light):
    parser.error("--freeze needs the complete run")
if args.freeze and (C.RESULTS / f"confirmation__{name}.json").exists():
    parser.error("the dev confirmation has been run for this name; the frozen file must not change")
FAMILIES = tuple(f for f in ("univariate", "sparse", "trees") if f not in args.skip)
modules = {"univariate": univariate}
if "sparse" in FAMILIES:
    from edgpu.selection import sparse
    modules["sparse"] = sparse
if "trees" in FAMILIES:
    from edgpu.selection import trees
    modules["trees"] = trees
if "predict" not in args.skip:
    from edgpu.selection import predict
started = time.time()


def log(message: str) -> None:
    print(f"[{time.time() - started:6.0f}s] {message}", flush=True)


def memo(key: str, compute):
    path = memo_dir / f"{key}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    value = compute()
    path.with_suffix(".tmp").write_bytes(pickle.dumps(value))
    path.with_suffix(".tmp").rename(path)
    log(f"done {key}")
    return value


# ----------------------------------------------------------------------------- features and labels

runs = {"base": [C.BASE], "ed": [C.PAIRS[p][0] for p in setting["pairs"]],
        "cos": [C.PAIRS[p][1] for p in setting["pairs"]]}[args.encoder]
basis = None
if args.basis:
    from edgpu import interpret

    kind, r = args.basis.split(":")
    basis = {"pca": interpret.pca_basis, "ica": interpret.ica_basis}[kind](runs[0], int(r))
matrices, z_stats = [], {}
for run in runs:  # features are z-scored per encoder, then averaged over encoders
    given = C.token_stats(C.cloud(run, "train")[1]) if args.variant == "train-stats" else None
    ids, matrix, n_tokens, z_stats[run] = C.features(run, queries, given, special=args.variant != "no-special",
                                                     per_question=args.variant == "per-question", basis=basis)
    matrices.append(matrix)
x = np.mean(matrices, 0, dtype=np.float32)
group = x.shape[1] // len(C.SUMMARIES)
names = C.feature_names(group)
cov = C.covariates(ids, n_tokens, "fever" if queries == "fever-test" else "hotpotqa")
w = {lab: C.label(lab, ids, queries) for lab in {real, *setting["pairs"], *setting["nulls"], *setting["extra"],
                                                  *(l for pair in setting["cross"] for l in pair)}}
log(f"{name}: {len(ids):,} questions, {x.shape[1]:,} features; {real}: {(w[real] > 0).sum():,} ED winners, "
    f"{(w[real] < 0).sum():,} cosine winners")

# ----------------------------------------------------------------------------- the three families

pooled_nulls = [n for n in setting["nulls"] if "pooled" in n or "flip" in n]
heavy_nulls = pooled_nulls[:2] if args.light else [n for n in setting["nulls"] if "512-seeds" not in n]


TREE_SHUFFLES = 50  # the trees' threshold is the largest importance in this many label shuffles: about 2% family-wise
tree_nulls: dict[str, list[dict]] = {"": [], "__resid": []}


def tree_null(matrix: np.ndarray, n_true: int, tag: str = "") -> dict:
    """The trees' label-shuffle threshold for a feature matrix. It depends on the questions and the
    class sizes, not on the label, so labels over about the same questions share one."""
    n = len(matrix)
    for null in tree_nulls[tag]:
        if abs(null["n"] - n) <= 0.05 * n and abs(null["n_true"] / null["n"] - n_true / n) <= 0.05:
            return null
    tree_nulls[tag].append(memo(f"trees-null__{n}-{n_true}{tag}",
                                lambda: trees.null_threshold(matrix, n_true, n_jobs=args.jobs, shuffles=TREE_SHUFFLES)))
    return tree_nulls[tag][-1]


def without_token_count(matrix: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """The features of the kept questions with the token count regressed out (a flexible basis of it)."""
    return univariate.residualise(matrix[keep], univariate.token_count_basis(cov["n_tokens"][keep]))


def run(family: str, label: str, residualised: bool = False):
    keep = w[label] != 0
    tag = "__resid" if residualised else ""
    matrix = without_token_count(x, keep) if residualised else x[keep]

    def compute():
        kw = {"null": tree_null(matrix, int((w[label] > 0).sum()), tag)} if family == "trees" else {}
        return modules[family].select(matrix, w[label][keep] > 0, n_jobs=args.jobs, **kw)

    return memo(f"{family}__{label}{tag}", compute)


sel = {lab: {"univariate": run("univariate", lab)} for lab in w}
for lab in (real, *heavy_nulls):
    for family in FAMILIES[1:]:
        sel[lab][family] = run(family, lab)
resid = {family: run(family, real, residualised=True) for family in FAMILIES}

# ----------------------------------------------------------------------------- the four conditions

d = {lab: s["univariate"].info["d"] for lab, s in sel.items()}
pair_d = np.stack([d[p] for p in setting["pairs"]])
checks = funnel([sel[real][f].selected for f in FAMILIES], d[real], pair_d,
                [s.selected for n in setting["nulls"] for s in sel[n].values()], [resid[f].selected for f in FAMILIES])
# The same conditions with the univariate family alone standing in for "two families": a
# longer list, kept apart, for when the sparse and tree methods lack power at this effect size.
candidates = (sel[real]["univariate"].selected & checks["same_sign"] & checks["no_null"]
              & resid["univariate"].selected)
order = ["two_families", "same_sign", "no_null", "token_count"]
passed, funnel_counts = np.ones(x.shape[1], bool), {}
for step in order:
    passed = passed & checks[step]
    funnel_counts[step] = {"features": int(passed.sum()), "columns": int(columns(passed, group).sum())}


def feature_row(k: int) -> dict:
    u = sel[real]["univariate"].info
    return {"feature": names[k], "column": int(k % group), "summary": C.SUMMARIES[k // group],
            "d": float(d[real][k]), "auc": float(u["auc"][k]), "mi": float(u["mi"][k]),
            "d_per_pair": {p: float(d[p][k]) for p in setting["pairs"]},
            "d_residualised": float(resid["univariate"].info["d"][k]),
            "families": [f for f in FAMILIES if sel[real][f].selected[k]],
            "families_residualised": [f for f in FAMILIES if resid[f].selected[k]],
            "null_hits": [f"{n}:{f}" for n in setting["nulls"] for f, s in sel[n].items() if s.selected[k]],
            **{step: bool(checks[step][k]) for step in (*order, "reported")}, "candidate": bool(candidates[k])}


any_family = np.any([sel[real][f].selected for f in FAMILIES], 0)


def family_summary(family: str, s) -> dict:
    out = {"n_selected": int(s.selected.sum()), "n_columns": int(columns(s.selected, group).sum()),
           "selected": [names[k] for k in np.nonzero(s.selected)[0]]}
    for key, value in s.info.items():  # scalars and settings; the per-feature arrays stay in the cache
        try:
            out[key] = json.loads(json.dumps(value, default=float))
        except (TypeError, ValueError):
            pass
    if family == "univariate":
        out.update(max_abs_d=float(np.abs(s.info["d"]).max()), median_abs_d=float(np.median(np.abs(s.info["d"]))),
                   **{f"n_{t}": int(s.info[t].sum()) for t in ("bh_welch", "bh_mw", "bh_mi")})
    return out


result = {
    "setting": args.setting, "name": name, "queries": queries, "encoder": args.encoder, "encoder_runs": runs,
    "variant": args.variant, "basis": args.basis, "light": args.light, "n_questions": len(ids),
    "n_features": x.shape[1], "summaries": list(C.SUMMARIES), "real_label": real,
    "labels": {lab: {"null": C.LABELS[lab].null, "a_wins": int((w[lab] > 0).sum()), "b_wins": int((w[lab] < 0).sum()),
                     **{f: family_summary(f, s) for f, s in families.items()}} for lab, families in sel.items()},
    "residualised": {f: family_summary(f, s) for f, s in resid.items()},
    "conditions": {
        "funnel": funnel_counts,
        "reported_features": [names[k] for k in np.nonzero(checks["reported"])[0]],
        "reported_columns": np.nonzero(columns(checks["reported"], group))[0].tolist(),
        "candidate_features_univariate_only": [names[k] for k in np.nonzero(candidates)[0]],
        "candidate_columns_univariate_only": np.nonzero(columns(candidates, group))[0].tolist(),
        "features_selected_by_any_family": [feature_row(k) for k in np.nonzero(any_family | candidates)[0]],
    },
}

# ----------------------------------------------------------------------------- the pattern as a whole


def r(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def agree(a: str, b: str) -> dict:
    """Correlation over features between the differences under two labels, beside what label
    shuffles give. Labels that share a model agree or disagree partly by construction."""
    keep = w[a] != 0
    models = lambda lab: {m for _, pair in C.LABELS[lab].terms for m in C.PAIRS[pair]}
    return {"shared_models": sorted(models(a) & models(b)),
            **memo(f"pattern__{a}--{b}", lambda: pattern_agreement(x[keep], w[a][keep] > 0, d[b]))}


pairs = setting["pairs"]
profile = {"d": {lab: np.round(d[lab], 5).tolist() for lab in (real, *pairs)},
           "between_matched_pairs": {f"{a}|{b}": agree(a, b) for i, a in enumerate(pairs) for b in pairs[i + 1:]},
           "between_halves": {f"{a}|{b}": agree(a, b) for a, b in setting["cross"][::2]},
           "real_with_null": {n: agree(n, real) for n in setting["nulls"]}}
by_summary = {}
for i, summary in enumerate(C.SUMMARIES):  # which summary carries the pattern
    part = slice(i * group, (i + 1) * group)
    by_summary[summary] = {
        "n_selected_univariate": int(sel[real]["univariate"].selected[part].sum()),
        "max_abs_d": float(np.abs(d[real][part]).max()),
        "r_between_pairs_mean": float(np.mean([r(d[a][part], d[b][part]) for j, a in enumerate(pairs) for b in pairs[j + 1:]]))}
profile["by_summary"] = by_summary
rho_tokens = np.array([stats.spearmanr(x[:, k], cov["n_tokens"])[0] for k in range(x.shape[1])])
selected_rho = lambda mask: float(np.median(np.abs(rho_tokens[mask]))) if mask.any() else None
profile["token_count"] = {  # do the selected features track question length?
    "median_abs_spearman_all_features": float(np.median(np.abs(rho_tokens))),
    **{f"median_abs_spearman_selected_{f}": selected_rho(s.selected) for f, s in sel[real].items()},
    **{f"median_abs_spearman_selected_{f}_residualised": selected_rho(s.selected) for f, s in resid.items()},
    "r_d_with_token_correlation": r(d[real], rho_tokens)}
result["profile"] = profile

# ----------------------------------------------------------------------------- plain properties of the question

# Words, names, split words, question type: what kind of question each method wins on, tested
# directly, and what the columns might merely stand in for. HotpotQA only (the tagged tables).
props = None
if queries in ("test", "dev"):
    props, prop_names = C.question_properties(queries)
    prop_sel = {lab: memo(f"properties__{lab}", lambda: univariate.select(props[w[lab] != 0], w[lab][w[lab] != 0] > 0, n_jobs=args.jobs))
                for lab in w}

    def property_row(k: int) -> dict:
        u = prop_sel[real].info
        signs = [np.sign(prop_sel[p_].info["auc"][k] - 0.5) for p_ in setting["pairs"]]
        return {"property": prop_names[k], "auc": float(u["auc"][k]), "d": float(u["d"][k]), "p_mw": float(u["p_mw"][k]),
                "selected": bool(prop_sel[real].selected[k]),
                "auc_per_pair": {p_: float(prop_sel[p_].info["auc"][k]) for p_ in setting["pairs"]},
                "same_sign_in_every_pair": bool(all(sg == np.sign(u["auc"][k] - 0.5) for sg in signs)),
                "auc_null": {n: float(prop_sel[n].info["auc"][k]) for n in setting["nulls"]},
                "null_hits": [n for n in setting["nulls"] if prop_sel[n].selected[k]],
                **({"auc_consistent": float(prop_sel["consistent"].info["auc"][k])} if "consistent" in w else {})}

    result["properties"] = {"names": prop_names, "rows": [property_row(k) for k in range(len(prop_names))],
                            "n_selected": {lab: int(s_.selected.sum()) for lab, s_ in prop_sel.items()}}

# ----------------------------------------------------------------------------- how predictable is the winner


def cv(key: str, matrix: np.ndarray, y: np.ndarray, y_eval: np.ndarray | None = None, cols: int | None = group, ks=KS):
    """Nested cross-validation with the selection inside the folds. Per-question scores stay in the cache."""
    out = memo(f"cv__{key}", lambda: predict.nested_cv(np.ascontiguousarray(matrix, dtype=np.float32), y, ks=ks, group=cols,
                                                         y_eval=y_eval, n_jobs=args.jobs))
    rows = [{k: row[k] for k in ("k", "auc", "ci", "auc_repeats", "auc_folds")} for row in out["by_k"]]
    return {"n_train": out["n_train"], "n_eval": out["n_eval"], "by_k": rows}


if "predict" not in args.skip:
    column = lambda v: np.asarray(v, dtype=np.float32).reshape(len(ids), -1)
    all_cov = np.stack(list(cov.values()), 1)
    pred = {real: cv(real, x, w[real])}
    for lab in (*pooled_nulls[: 2 if args.light else None], *(() if args.light else (*setting["pairs"], *setting["extra"]))):
        pred[lab] = cv(lab, x, w[lab])
    for a, b in setting["cross"]:
        pred[f"train {a}, test {b}"] = cv(f"{a}--{b}", x, w[a], w[b])
    pred["baseline: token count"] = cv("base-tokens", column(cov["n_tokens"]), w[real], cols=None)
    pred["baseline: tokens, words, word pieces per word"] = cv("base-cov", column(all_cov), w[real], cols=None)
    if props is not None:
        pred["baseline: plain properties of the question"] = cv("base-props", props, w[real], cols=None)
        for lab in pooled_nulls[:2]:
            pred[f"baseline: plain properties, {lab}"] = cv(f"base-props__{lab}", props, w[lab], cols=None)
        for a, b in setting["cross"][:2]:
            pred[f"baseline: plain properties, train {a}, test {b}"] = cv(f"base-props__{a}--{b}", props, w[a], w[b], cols=None)
        pred["columns and plain properties together"] = cv("with-props", np.hstack([x, props]), w[real], cols=None)
        pred["plain properties regressed out of the columns"] = cv("resid-props", univariate.residualise(x, props), w[real])
    if not args.light:
        if args.encoder == "base" and basis is None and args.variant == "default":
            sv, _ = C.singular_features(C.cloud(C.BASE, queries)[1], *z_stats[C.BASE])
            pred["baseline: singular values of the question's token matrix"] = cv("base-sv", column(sv), w[real], cols=None)
        pred["token count regressed out of the columns"] = cv(
            "resid", univariate.residualise(x, univariate.token_count_basis(cov["n_tokens"])), w[real])
        for i, summary in enumerate(C.SUMMARIES):
            pred[f"only the {summary} of each column"] = cv(f"only-{summary}", x[:, i * group:(i + 1) * group], w[real],
                                                            ks=(10, None))
        # The reference band for every AUC above: the same call on shuffled labels. The bootstrap
        # interval of nested_cv is too narrow to serve as a test against chance (1.3 to 1.7 times
        # too narrow on null labels), so an AUC counts as above chance only beside this band.
        rng_shuffle = np.random.default_rng(12345)
        band = [cv(f"shuffle-{s}", x, rng_shuffle.permutation(w[real]), ks=(10, None)) for s in range(SHUFFLES_CV)]
        pred["reference band: shuffled real label"] = {
            str(k): {"aucs": [b["by_k"][i]["auc"] for b in band], "max": max(b["by_k"][i]["auc"] for b in band),
                     "sd": float(np.std([b["by_k"][i]["auc"] for b in band]))} for i, k in enumerate((10, None))}
    result["predictability"] = pred

# ----------------------------------------------------------------------------- positive control: a planted effect

if not args.light and "planted" not in args.skip:
    # A shuffled label carries no signal. A shift of known size is added to one random feature
    # for the questions labelled True; every family should find it and nothing else.
    rng = np.random.default_rng(0)
    keep = w[real] != 0
    y_shuffled = rng.permutation(w[real][keep] > 0)
    planted = {}
    for size in (0.0, 0.1, 0.15, 0.2):
        k = int(rng.integers(x.shape[1]))
        x_planted = x[keep].copy()
        x_planted[y_shuffled, k] += size * x_planted[:, k].std()
        found = {}
        for family in FAMILIES:
            kw = {"n_jobs": args.jobs, **({"null": tree_null(x[keep], int(y_shuffled.sum()))} if family == "trees" else {})}
            s = memo(f"planted-{size}__{family}", lambda: modules[family].select(x_planted, y_shuffled, **kw))
            found[family] = {"planted_feature_selected": bool(s.selected[k]),
                             "other_features_selected": int(s.selected.sum() - s.selected[k])}
        planted[f"{size} sd"] = {"feature": names[k], **found}
    result["positive_control_planted"] = planted

out = C.RESULTS / f"selection__{name}.json"
out.write_text(json.dumps(result))
log(f"written to {out.relative_to(C.ROOT)}")

# ----------------------------------------------------------------------------- frozen file for stage 3

if args.freeze:
    if frozen_path.exists():
        parser.error(f"{frozen_path.name} exists; it is written once")
    k_best = predict.choose_k(memo(f"cv__{real}", lambda: None))
    listed = lambda mask: [{"feature": names[k], "index": int(k), "d_test": float(d[real][k])} for k in np.nonzero(mask)[0]]
    frozen = {
        "name": name, "setting": args.setting, "encoder_runs": runs, "variant": args.variant,
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "discovery_questions": queries, "confirmation_questions": "dev",
        "real_label": real, "pairs": list(setting["pairs"]), "nulls": pooled_nulls, "extra": list(setting["extra"]),
        "z_stats": {run: {"mu": s[0].tolist(), "sd": s[1].tolist()} for run, s in z_stats.items()},
        "feature_names": names,
        "reported_features": listed(checks["reported"]),
        "candidate_features_univariate_only": listed(candidates),
        "features_passing_bh_welch": listed(sel[real]["univariate"].info["bh_welch"]),
        "profile_d_test": d[real].tolist(),
        "classifiers": {
            "primary": predict.fit(x, w[real], k_best, group=group),
            "all-columns": predict.fit(x, w[real], None, group=group),
            **({"trained-on-consistent": predict.fit(x, w["consistent"], None, group=group)} if "consistent" in w else {}),
        },
        "properties": {
            "names": prop_names,
            "test": [{"property": row["property"], "auc_test": row["auc"], "selected_on_test": row["selected"],
                      "same_sign_in_every_pair": row["same_sign_in_every_pair"], "null_hits": row["null_hits"]}
                     for row in result["properties"]["rows"]],
            "classifier": predict.fit(props.astype(np.float32), w[real], None, group=None),
        },
        "cross_validated_auc_on_test": result["predictability"],
        "plan": {
            "primary": "AUC of classifier 'primary' on the dev questions against the pooled label of the same matched pairs. "
                       "Confirmed if the lower end of its 95% bootstrap interval is above 0.5.",
            "pattern": "Correlation over all features between the standardised differences on test and on dev (pooled label). "
                       "Confirmed if it exceeds the 95th percentile of the same correlation under 1,000 shuffles of the dev label.",
            "features": "Each reported feature: same sign on dev and one-sided Welch p < 0.05 after Holm's correction over the "
                        "reported features. The univariate-only candidates and the features passing Benjamini-Hochberg on test "
                        "are secondary lists, tested the same way.",
            "properties": "Each plain property that was selected on test with the same sign in every matched pair and no null hit: "
                          "confirmed if its dev AUC is on the same side of 0.5 with a 95% bootstrap interval that excludes 0.5. "
                          "The property classifier: confirmed like the primary classifier.",
            "controls": "The same numbers for the null labels built on dev, which should show nothing.",
            "rule": "Evaluated once. Nothing in this file or in the method changes afterwards.",
        },
    }
    frozen_path.write_text(json.dumps(frozen))
    log(f"frozen file written to {frozen_path.relative_to(C.ROOT)}")
