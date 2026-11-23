from __future__ import annotations

import pytrec_eval

K_VALUES = (1, 5, 10, 100, 1000)


def evaluate(qrels: dict[str, dict[str, int]], run: dict[str, dict[str, float]],
             k_values: tuple[int, ...] = K_VALUES) -> dict[str, float]:
    # rounded to 5 decimals like BEIR
    ks = ",".join(str(k) for k in k_values)
    per_query = pytrec_eval.RelevanceEvaluator(qrels, {f"ndcg_cut.{ks}", f"recall.{ks}", f"map_cut.{ks}"}).evaluate(run)
    out = {}
    for k in k_values:
        for ours, theirs in (("ndcg", "ndcg_cut"), ("recall", "recall"), ("map", "map_cut")):
            out[f"{ours}@{k}"] = round(sum(s[f"{theirs}_{k}"] for s in per_query.values()) / len(per_query), 5)
    return out


def per_query_ndcg10(qrels: dict[str, dict[str, int]], run: dict[str, dict[str, float]]) -> dict[str, float]:
    scores = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"}).evaluate(run)
    return {q: s["ndcg_cut_10"] for q, s in scores.items()}
