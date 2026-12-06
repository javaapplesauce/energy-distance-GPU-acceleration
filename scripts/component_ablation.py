"""Stage 5 of the component analysis (``docs/next_steps.md`` section 4): do the models rely on
a column, and which part of energy distance is responsible?

``--part ablate`` sets each of the 768 columns in turn to its average and records the change
in every question's margin on the 50,000-passage sample. ``--part split`` gives each column its
exact part of every margin. Both keep a [questions, 768] matrix under ``cache/components/`` and
write a summary to ``results/components/``. A later call reuses the matrix, so two options need
no GPU: ``--columns`` compares the listed columns with random ones, and ``--label`` splits the
effects by ED winners and cosine winners (give a null label beside a real one).

``--part decompose`` reads every model's full-corpus scores under three scorings and splits
each matched pair's ED-minus-cosine difference into all tokens instead of their centre,
distance instead of angle, and the trained weights. No GPU.

    uv run python scripts/component_ablation.py --part ablate split --device cuda:1
    uv run python scripts/component_ablation.py --part ablate --runs ed128-s42 cos128-s42 --validate 24 --device cuda:0
    uv run python scripts/component_ablation.py --part ablate split --columns 308 12 77 --label pooled null-seeds-pooled
    uv run python scripts/component_ablation.py --part decompose --scale 100
    uv run python scripts/component_ablation.py --part decompose --scale 100 --queries dev
"""

import argparse
import json

import numpy as np
import torch

from edgpu import ablation as A
from edgpu import components as C
from edgpu.data import ROOT, query_set
from edgpu.timing import Stopwatch, device_name, timed

SUBSET = "report50k"
KIND = {"ablate": "ablation", "split": "split"}  # --part -> name of the matrix and summary files
SCALE100_RUNS = [run for pair in C.SCALE100 for run in C.PAIRS[pair]]

parser = argparse.ArgumentParser()
parser.add_argument("--part", nargs="+", required=True, choices=["ablate", "split", "decompose"])
parser.add_argument("--runs", nargs="+", default=SCALE100_RUNS, choices=list(C.RUNS), metavar="RUN",
                    help="keys of edgpu.components.RUNS (default: the eight runs at loss scale 100)")
parser.add_argument("--device", default="cuda:1")
parser.add_argument("--n-wrong", type=int, default=200, help="ablate: wrong passages kept as candidates per question")
parser.add_argument("--validate", type=int, default=0, metavar="N",
                    help="ablate: also rescore all passages for N columns (half with the largest effect, half random)")
parser.add_argument("--recompute", action="store_true", help="do not reuse the matrices under cache/components/")
parser.add_argument("--columns", type=int, nargs="+", help="columns to compare with random sets of the same size")
parser.add_argument("--label", nargs="+", default=[], choices=list(C.LABELS), metavar="LABEL",
                    help="labels of edgpu.components.LABELS (test questions): effects split by who wins")
parser.add_argument("--queries", default="test", choices=["test", "dev"],
                    help="decompose: the test questions, or the 4,358 held-out dev questions")
parser.add_argument("--scale", type=int, default=100, choices=[100, 20],
                    help="decompose: loss scale of the matched pairs")
args = parser.parse_args()


def write(name: str, result: dict) -> str:
    path = C.RESULTS / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))
    return str(path.relative_to(ROOT))


def compute_ablation(run: str, v: A.Vectors) -> dict:
    sim, clock = C.RUNS[run].sim, Stopwatch(args.device)
    wrong = A.top_wrong(sim, v.queries, v.docs, v.relevant, args.n_wrong, args.device)
    candidates_s = clock.lap()
    change, margin = A.ablation_changes(sim, v.queries, v.docs, v.relevant, wrong, args.device)
    seconds = {"candidates": candidates_s, "ablation": clock.lap()}
    return {"query_ids": v.query_ids, "matrix": change, "margin": margin, "wrong": wrong.int(),
            "info": {"source": v.source, "n_passages": len(v.docs), "n_wrong": args.n_wrong,
                     "device": device_name(args.device), "seconds": seconds}}


def compute_split(run: str, v: A.Vectors) -> dict:
    sim, clock = C.RUNS[run].sim, Stopwatch(args.device)
    margin, wrong = A.exact_margins(sim, v.queries, v.docs, v.relevant, args.device)
    scan_s = clock.lap()
    parts = A.split_margin(sim, v.queries, v.docs, v.relevant, wrong, args.device)
    seconds = {"score_all_passages": scan_s, "split": clock.lap()}
    residual = (parts.sum(1) - margin).abs()  # the parts must add up to the margin the scoring functions give
    check = {"max_abs_residual": float(residual.max()), "mean_abs_residual": float(residual.mean())}
    return {"query_ids": v.query_ids, "matrix": parts.float(), "margin": margin, "wrong": wrong.int(),
            "info": {"source": v.source, "n_passages": len(v.docs), "device": device_name(args.device),
                     "seconds": seconds, "sum_check": check}}


def validate(run: str, v: A.Vectors, saved: dict) -> None:
    """Compare the candidate version with rescoring all passages, on the columns where it matters
    most (largest mean absolute change) and on random other columns."""
    r, n_top = C.RUNS[run], args.validate // 2
    top = saved["matrix"].abs().mean(0).topk(n_top).indices.tolist()
    rest = [j for j in range(saved["matrix"].shape[1]) if j not in top]
    random = sorted(np.random.default_rng(0).choice(rest, args.validate - n_top, replace=False).tolist())
    columns = top + random
    (exact, exact_wrong), seconds = timed(
        lambda: A.exact_ablation_changes(r.sim, v.queries, v.docs, v.relevant, columns, args.device), args.device)
    report = {"run": run, "model": r.model, "sim": r.sim, "subset": SUBSET, "columns_with_largest_effect": top,
              "random_columns": random,
              **A.validation(saved["matrix"], saved["wrong"].long(), exact, exact_wrong, columns),
              "device": device_name(args.device), "seconds_per_exact_pass": seconds / (args.validate + 1),
              "seconds_all_columns_from_candidates": saved["info"]["seconds"]}
    out = write(f"ablation_validation__{r.model}", report)
    print(f"{r.model} | {r.sim} | {args.validate} columns rescored on all {len(v.docs):,} passages "
          f"({report['seconds_per_exact_pass']:.1f} s each): largest discrepancy {report['max_abs_discrepancy']:.2e} "
          f"(mean absolute change {report['mean_abs_change_exact']:.2e}), best wrong passage outside the candidates "
          f"in {report['share_best_wrong_outside_candidates']:.4%} of cases -> {out}", flush=True)


def spread(run: str) -> np.ndarray:
    """Each column's standard deviation over the model's query tokens: what a column's effect follows
    whatever it means, so the listed columns are compared with random columns of the same spread."""
    if run not in _spread:
        _spread[run] = A.load_vectors(run, SUBSET).queries.flat.double().std(0).numpy()
    return _spread[run]


_spread: dict[str, np.ndarray] = {}


def summarise(part: str, run: str, saved: dict) -> None:
    r, m, margin = C.RUNS[run], saved["matrix"].numpy(), saved["margin"].numpy()
    result = {"run": run, "model": r.model, "sim": r.sim, "max_seq_len": r.max_seq_len, "subset": SUBSET,
              "n_questions": len(m), **saved["info"],
              "margin": {"mean": float(margin.mean()), "share_positive": float((margin > 0).mean())},
              "columns": A.column_summary(m)}
    if part == "split":
        result["columns"]["share_of_margin"] = (m.sum(0, dtype=np.float64) / margin.sum()).tolist()
    if args.columns:
        result["columns_vs_random"] = A.compare_columns(m, args.columns)
        result["columns_vs_random_of_the_same_spread"] = A.compare_columns(m, args.columns, matched_on=spread(run))
    for name in args.label:
        w = C.label(name, saved["query_ids"])
        by_label = result.setdefault("by_label", {})
        # The margin itself is split too: a label built from this model's outcome separates its margins,
        # and with them many columns at once.
        whole = A.by_winner(margin[:, None], w)
        whole = {"ed_winners": whole["ed_winners"]["mean"][0], "cos_winners": whole["cos_winners"]["mean"][0],
                 "difference": whole["difference"]["mean"][0], "se": whole["difference"]["se"][0]}
        by_label[name] = {"null": C.LABELS[name].null, "margin": whole, **A.by_winner(m, w),
                          "margin_fitted_out": A.by_winner(m, w, margin)}
        if args.columns:
            by_label[name]["columns_vs_random"] = {"ed_winners": A.compare_columns(m[w > 0], args.columns),
                                                   "cos_winners": A.compare_columns(m[w < 0], args.columns)}
            by_label[name]["columns_vs_random_of_the_same_spread"] = {
                side: A.compare_columns(m[keep], args.columns, matched_on=spread(run))
                for side, keep in (("ed_winners", w > 0), ("cos_winners", w < 0))}
    out = write(f"{KIND[part]}__{r.model}", result)
    largest = np.argsort(result["columns"]["mean_abs"])[::-1][:3]
    seconds = " + ".join(f"{k} {s:.1f} s" for k, s in saved["info"]["seconds"].items())
    print(f"{r.model} | {r.sim} | {part} | mean margin {result['margin']['mean']:+.4f} | largest mean absolute effect: "
          + ", ".join(f"column {j} ({result['columns']['mean_abs'][j]:.4f})" for j in largest)
          + (f" | sum check {saved['info']['sum_check']['max_abs_residual']:.1e}" if part == "split" else "")
          + f" | {seconds} -> {out}", flush=True)
    if args.columns:
        c = result["columns_vs_random"]["mean_abs"]
        print(f"    listed columns: mean absolute effect {c['listed']:.5f}, random sets {c['random_mean']:.5f} "
              f"({c['random_95'][0]:.5f} to {c['random_95'][1]:.5f}), share of random sets at least as large "
              f"{c['share_random_at_least']:.3f}; random sets of the same spread "
              f"{result['columns_vs_random_of_the_same_spread']['mean_abs']['share_random_at_least']:.3f}", flush=True)
    for name, row in result.get("by_label", {}).items():
        sides = "questions on the two sides of a null comparison" if row["null"] else "ED and cosine winners"
        print(f"    {name}: {row['n_ed_winners']:,} and {row['n_cos_winners']:,} {sides}; their mean effects differ by "
              f"more than 1.96 standard errors in {row['n_columns_beyond_1.96_se']} of {m.shape[1]} columns, their "
              f"margins by {row['margin']['difference'] / row['margin']['se']:+.1f} standard errors; with the margin "
              f"fitted out, {row['margin_fitted_out']['n_columns_beyond_1.96_se']} columns", flush=True)


def reusable(saved: dict, run: str) -> bool:
    """A kept matrix counts only for the vectors and the candidate count it was computed from."""
    info = saved["info"]
    return info["source"] == A.vectors_path(run, SUBSET).name and info.get("n_wrong", args.n_wrong) == args.n_wrong


def matrices(part: str) -> None:
    for run in args.runs:
        path = A.matrix_path(KIND[part], run)
        saved = torch.load(path) if path.exists() and not args.recompute else None
        v = None
        if saved is None or not reusable(saved, run):
            v = A.load_vectors(run, SUBSET)
            saved = (compute_ablation if part == "ablate" else compute_split)(run, v)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(saved, path)
        if part == "ablate" and args.validate:
            validate(run, v or A.load_vectors(run, SUBSET), saved)
        summarise(part, run, saved)


def decompose() -> None:
    pairs = C.SCALE100 if args.scale == 100 else C.SCALE20
    query_ids = query_set(args.queries)[0]
    folder = C.RESULTS / ("full" if args.queries == "test" else "full-dev")
    scores, missing = {}, []
    for run in dict.fromkeys(run for pair in pairs for run in C.PAIRS[pair]):
        files = [folder / C.RUNS[run].model / f"{s}_per_query_ndcg10.json" for s in A.SCORINGS]
        if not all(f.exists() for f in files):
            missing.append(run)
            continue
        per_query = [json.loads(f.read_text()) for f in files]
        scores[run] = {s: np.array([p[q] for q in query_ids]) for s, p in zip(A.SCORINGS, per_query)}
    models = {run: {"model": C.RUNS[run].model, "trained_with": C.RUNS[run].sim, "max_seq_len": C.RUNS[run].max_seq_len,
                    **A.scoring_contrasts(s)} for run, s in scores.items()}
    result = {"scale": args.scale, "queries": args.queries, "corpus": "full", "n_questions": len(query_ids),
              "missing": missing, "models": models, "pairs": {}}
    done = [pair for pair in pairs if all(run in scores for run in C.PAIRS[pair])]
    for pair in done:
        ed, cos = (scores[run] for run in C.PAIRS[pair])
        # The labels of stages 0 to 4 use the scores saved earlier under results/full/; these must be the same.
        off = np.abs(ed["ed"] - cos["cos"] - C.pair_delta(pair, query_ids, args.queries)).max()
        result["pairs"][pair] = {"ed_model": C.PAIRS[pair][0], "cos_model": C.PAIRS[pair][1], **A.decompose(ed, cos),
                                 "max_abs_difference_from_label_delta": float(off)}
    if len(done) > 1:  # every part is a mean over questions, so pooling pairs is averaging their models per question
        mean = lambda side: {s: np.mean([scores[C.PAIRS[pair][side]][s] for pair in done], axis=0) for s in A.SCORINGS}
        result["pooled"] = {"pairs": done, **A.decompose(mean(0), mean(1))}
    out = write(f"decomposition__scale{args.scale}" + ("" if args.queries == "test" else f"-{args.queries}"), result)

    fmt = lambda p: f"{p['mean']:+.5f} ({p['ci95'][0]:+.4f} to {p['ci95'][1]:+.4f})"
    print(f"{len(query_ids):,} {args.queries} questions, full corpus, loss scale {args.scale}, NDCG@10; "
          "95% intervals over questions")
    print("| model | trained with | ed | centre | cos | ed - centre (tokens) | centre - cos (distance) |")
    print("|---|---|---|---|---|---|---|")
    for run, row in result["models"].items():
        n = row["ndcg10"]
        print(f"| {run} | {row['trained_with']} | {n['ed']:.5f} | {n['centre']:.5f} | {n['cos']:.5f} | "
              f"{fmt(row['tokens'])} | {fmt(row['distance'])} |")
    print("| pair | scoring changed in | tokens | distance | weights | sum | ED - cosine | largest residual |")
    print("|---|---|---|---|---|---|---|---|")
    for pair, row in {**result["pairs"], **({"pooled": result["pooled"]} if "pooled" in result else {})}.items():
        for name, order in row["orders"].items():
            where = name.removeprefix("scoring_changed_in_").removesuffix("_model")
            print(f"| {pair} | {where} model | {fmt(order['tokens'])} | {fmt(order['distance'])} | "
                  f"{fmt(order['weights'])} | {order['sum_of_parts']:+.5f} | {fmt(row['total'])} | "
                  f"{order['max_abs_residual']:.1e} |")
    if result["pairs"]:
        off = max(row["max_abs_difference_from_label_delta"] for row in result["pairs"].values())
        print(f"largest difference between a question's ED - cosine here and in the labels (results/full/): {off:.1e}")
    if missing:
        print(f"not scored three ways yet: {', '.join(missing)}")
    print(f"written to {out}", flush=True)


for part in args.part:
    if part == "decompose":
        decompose()
    else:
        matrices(part)
