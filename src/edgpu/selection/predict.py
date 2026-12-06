from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from . import auc

STRENGTHS = (1e3, 1e2, 1e1, 1e0, 1e-1, 1e-2)
INNER_FOLDS = 3
BOOTSTRAP = 1000
MAX_ITER = 5000
TOL = 1e-6


def _stream(seed: int, *key: int) -> np.random.SeedSequence:
    return np.random.SeedSequence(seed, spawn_key=key)


def _fold_ids(labels: np.ndarray, folds: int, rng: np.random.Generator) -> np.ndarray:
    fold = np.empty(len(labels), dtype=np.int64)
    start = 0
    for value in np.unique(labels):
        rows = rng.permutation(np.nonzero(labels == value)[0])
        fold[rows] = (start + np.arange(len(rows))) % folds
        start += len(rows)
    return fold


def _welch_t(x: np.ndarray, pos: np.ndarray) -> np.ndarray:
    a, b = x[pos], x[~pos]
    diff = a.mean(0, dtype=np.float64) - b.mean(0, dtype=np.float64)
    var = a.var(0, dtype=np.float64, ddof=1) / len(a) + b.var(0, dtype=np.float64, ddof=1) / len(b)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = diff / np.sqrt(var)
    return np.where(np.isnan(t), 0.0, t)


def _ranked_columns(x: np.ndarray, pos: np.ndarray, group: int) -> np.ndarray:
    return np.argsort(-np.abs(_welch_t(x, pos)).reshape(-1, group).max(0), kind="stable")


def _features_of(columns: np.ndarray, group: int, p: int) -> np.ndarray:
    return (np.arange(0, p, group)[:, None] + np.sort(columns)).ravel()


def _standardised(x: np.ndarray, features: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = x[:, features].astype(np.float64)
    mean, sd = z.mean(0), z.std(0)
    sd[sd == 0] = 1.0
    return (z - mean) / sd, mean, sd


def _logistic_path(z: np.ndarray, pos: np.ndarray, strengths: tuple[float, ...]):
    model = LogisticRegression(warm_start=True, max_iter=MAX_ITER, tol=TOL)
    for strength in strengths:
        model.set_params(C=1.0 / (strength * z.shape[1])).fit(z, pos)
        yield model.coef_[0].copy(), float(model.intercept_[0])


def _recipe(x: np.ndarray, y: np.ndarray, ks, group: int | None, seed) -> list[dict]:
    with threadpool_limits(limits=1):
        x, pos = x[y != 0], y[y != 0] > 0
        p = x.shape[1]
        width = group or p
        inner = _fold_ids(pos, INNER_FOLDS, np.random.default_rng(seed))
        cv_auc = np.zeros((len(ks), len(STRENGTHS)))
        for f in range(INNER_FOLDS):
            x_fit, pos_fit, x_val, pos_val = x[inner != f], pos[inner != f], x[inner == f], pos[inner == f]
            order = _ranked_columns(x_fit, pos_fit, width)
            for i, k in enumerate(ks):
                features = _features_of(order[:k], width, p)
                z, mean, sd = _standardised(x_fit, features)
                z_val = (x_val[:, features] - mean) / sd
                for j, (coef, _) in enumerate(_logistic_path(z, pos_fit, STRENGTHS)):
                    cv_auc[i, j] += auc(z_val @ coef, pos_val) / INNER_FOLDS
        order = _ranked_columns(x, pos, width)
        models = []
        for i, k in enumerate(ks):
            columns = order[:k]
            features = _features_of(columns, width, p)
            z, mean, sd = _standardised(x, features)
            strength = STRENGTHS[int(np.argmax(cv_auc[i]))]
            coef, intercept = next(_logistic_path(z, pos, (strength,)))
            models.append({
                "k": k, "group": group, "strength": strength, "columns": columns.tolist(),
                "features": features.tolist(), "mean": mean.tolist(), "sd": sd.tolist(),
                "coef": coef.tolist(), "intercept": intercept, "scale": float((z @ coef).std()) or 1.0,
                "cv_auc": cv_auc[i].tolist(), "n_train": int(len(pos)),
            })
        return models


def fit(x: np.ndarray, y: np.ndarray, k: int | None, group: int | None = 768, seed=0) -> dict:
    return _recipe(x, np.asarray(y), [k if group else None], group, seed)[0]


def score(model: dict, x: np.ndarray) -> np.ndarray:
    z = (x[:, model["features"]] - np.asarray(model["mean"])) / np.asarray(model["sd"])
    return z @ np.asarray(model["coef"]) / model["scale"]


def _held_out(x: np.ndarray, y: np.ndarray, held: np.ndarray, ks, group: int | None,
              seed) -> tuple[np.ndarray, list[float], list[list[int]]]:
    models = _recipe(x[~held], y[~held], ks, group, seed)
    x_held = x[held]
    with threadpool_limits(limits=1):
        scores = np.stack([score(m, x_held) for m in models])
    return scores, [m["strength"] for m in models], [m["columns"] for m in models]


def _resampled_aucs(scores: np.ndarray, pos: np.ndarray, rows: np.ndarray) -> np.ndarray:
    ranks, drawn = rankdata(scores[rows], axis=1), pos[rows]
    n_pos = drawn.sum(1)
    return ((ranks * drawn).sum(1) - n_pos * (n_pos + 1) / 2) / (n_pos * (rows.shape[1] - n_pos))


def auc_interval(scores: np.ndarray, pos: np.ndarray, seed=0) -> list[float]:
    pos = np.asarray(pos, dtype=bool)
    rows = np.random.default_rng(seed).integers(0, len(pos), (BOOTSTRAP, len(pos)))
    low, high = np.percentile(_resampled_aucs(scores, pos, rows), [2.5, 97.5])
    return [float(low), float(high)]


def nested_cv(x: np.ndarray, y: np.ndarray, ks=(1, 2, 5, 10, 20, 50, None), group: int | None = 768,
              folds: int = 5, repeats: int = 3, seed: int = 0, y_eval: np.ndarray | None = None,
              n_jobs: int = 8) -> dict:
    y = np.asarray(y)
    y_eval = y if y_eval is None else np.asarray(y_eval)
    ks = list(ks) if group else [None]
    fold = np.stack([_fold_ids(y, folds, np.random.default_rng(_stream(seed, r))) for r in range(repeats)])
    jobs = [(r, f) for r in range(repeats) for f in range(folds)]
    done = Parallel(n_jobs=n_jobs)(
        delayed(_held_out)(x, y, fold[r] == f, ks, group, _stream(seed, r, f)) for r, f in jobs)

    scores = np.zeros((repeats, len(ks), len(y)))
    kept = np.zeros((len(ks), group or x.shape[1]))
    strengths = [[[] for _ in range(repeats)] for _ in ks]
    for (r, f), (held_scores, chosen, columns) in zip(jobs, done):
        scores[r][:, fold[r] == f] = held_scores
        for i in range(len(ks)):
            strengths[i][r].append(chosen[i])
            kept[i, columns[i]] += 1

    judged = y_eval != 0
    pos, mean = y_eval[judged] > 0, scores.mean(0)[:, judged]
    by_k = []
    for i, k in enumerate(ks):
        inside = [auc(scores[r, i, judged & (fold[r] == f)], y_eval[judged & (fold[r] == f)] > 0) for r, f in jobs]
        by_k.append({
            "k": k, "auc": auc(mean[i], pos), "ci": auc_interval(mean[i], pos, seed),
            "auc_repeats": [auc(scores[r, i, judged], pos) for r in range(repeats)],
            "auc_folds": float(np.mean(inside)), "strengths": strengths[i], "kept": (kept[i] / len(jobs)).tolist(),
        })
    return {
        "by_k": by_k, "scores": {k: scores[:, i].mean(0) for i, k in enumerate(ks)}, "fold": fold,
        "n_train": int((y != 0).sum()), "n_eval": int(judged.sum()),
        "settings": {"group": group, "folds": folds, "repeats": repeats, "seed": seed, "strengths": list(STRENGTHS),
                     "inner_folds": INNER_FOLDS, "bootstrap": BOOTSTRAP},
    }


def choose_k(cv_result: dict) -> int | None:
    best = max(cv_result["by_k"], key=lambda row: (row["auc"], -(np.inf if row["k"] is None else row["k"])))
    return best["k"]
