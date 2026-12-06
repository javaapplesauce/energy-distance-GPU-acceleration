from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from . import Selection, auc

MODEL = {
    "learning_rate": 0.05,
    "max_iter": 300,
    "max_leaf_nodes": 8,
    "max_depth": 3,
    "min_samples_leaf": 50,
    "early_stopping": True,
    "validation_fraction": 0.2,
    "n_iter_no_change": 20,
}


def split_features(model: HistGradientBoostingClassifier) -> np.ndarray:
    nodes = np.concatenate([tree.nodes for stage in model._predictors for tree in stage])
    return np.unique(nodes["feature_idx"][nodes["is_leaf"] == 0])


def held_out_importance(model: HistGradientBoostingClassifier, x: np.ndarray, y: np.ndarray, repeats: int = 5,
                        seed: int = 0, features: Iterable[int] | None = None) -> tuple[np.ndarray, float]:
    x = np.array(x, dtype=np.float64)
    whole = auc(model.decision_function(x), y)
    importance = np.zeros(x.shape[1])
    for j in split_features(model) if features is None else sorted(set(features)):
        rng = np.random.default_rng([seed, j])
        column = x[:, j].copy()
        for _ in range(repeats):
            x[:, j] = rng.permutation(column)
            importance[j] += (whole - auc(model.decision_function(x), y)) / repeats
        x[:, j] = column
    return importance, whole


def _fold(x: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray, seed: int,
          repeats: int) -> tuple[np.ndarray, float, np.ndarray]:
    with threadpool_limits(1, user_api="openmp"):
        model = HistGradientBoostingClassifier(**MODEL, random_state=seed).fit(x[train], y[train])
        importance, whole = held_out_importance(model, x[test], y[test], repeats, seed)
    used = np.zeros(x.shape[1], dtype=bool)
    used[split_features(model)] = True
    return importance, whole, used


def _cross_validate(x: np.ndarray, labelings: list[np.ndarray], seeds: list[int], n_jobs: int, folds: int,
                    repeats: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    jobs = []
    for y, seed in zip(labelings, seeds):
        fold_seeds = np.random.SeedSequence(seed).generate_state(folds)
        splits = StratifiedKFold(folds, shuffle=True, random_state=seed).split(y, y)
        jobs += [(y, train, test, int(s)) for (train, test), s in zip(splits, fold_seeds)]
    done = Parallel(n_jobs=min(n_jobs, len(jobs)))(delayed(_fold)(x, *job, repeats) for job in jobs)
    importance, whole, used = (np.array(part) for part in zip(*done))
    shape = (len(labelings), folds)
    return importance.reshape(*shape, -1), whole.reshape(shape), used.reshape(*shape, -1)


def _settings(folds: int, repeats: int) -> dict:
    return {"folds": folds, "repeats": repeats, "model": MODEL}


def null_threshold(x: np.ndarray, n_true: int, seed: int = 0, n_jobs: int = 8, folds: int = 5, repeats: int = 5,
                   shuffles: int = 10) -> dict:
    rngs = [np.random.default_rng([seed, s]) for s in range(shuffles)]
    labelings = [rng.permutation(np.arange(len(x)) < n_true) for rng in rngs]
    seeds = [int(rng.integers(2**32)) for rng in rngs]
    importance, whole, used = _cross_validate(x, labelings, seeds, n_jobs, folds, repeats)
    mean, used = importance.mean(1), used.any(1)
    return {
        "threshold": float(mean.max()),
        "max": mean.max(1).tolist(),
        "sd": float(mean[used].std()),
        "auc": whole.mean(1).tolist(),
        "n_split": used.sum(1).tolist(),
        "n": len(x), "p": x.shape[1], "n_true": int(n_true), "seed": seed, "shuffles": shuffles,
        "settings": _settings(folds, repeats),
    }


def select(x: np.ndarray, y: np.ndarray, seed: int = 0, n_jobs: int = 8, folds: int = 5, repeats: int = 5,
           null: dict | None = None, null_shuffles: int = 10) -> Selection:
    y = np.asarray(y).astype(bool)
    settings = _settings(folds, repeats)
    if null is None:
        null = null_threshold(x, int(y.sum()), seed, n_jobs, folds, repeats, null_shuffles)
    importance, whole, used = (part[0] for part in _cross_validate(x, [y], [seed], n_jobs, folds, repeats))
    score = importance.mean(0)
    return Selection(score > null["threshold"], score, {
        "n": len(y), "n_true": int(y.sum()),
        "auc": float(whole.mean()),
        "auc_folds": whole.tolist(),
        "threshold": null["threshold"],
        "null": null,
        "importance_sd": importance.std(0),
        "split_folds": used.sum(0),
        "n_split": int(used.any(0).sum()),
        "settings": {**settings, "seed": seed},
    })
