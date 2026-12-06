"""Family 3 of stage 2: gradient-boosted trees, judged by permutation importance on held-out questions.

Trees split a feature at a threshold, so they can catch what the linear families miss: a
feature that matters only in its top decile, or only for outlier questions. A feature's
**importance** is how far the model's AUC on questions it was not fitted to falls when that
feature's values are shuffled among those questions. It is measured on held-out folds because
a boosted model fits noise readily: on its own training rows every feature it split on looks
important.

The threshold is family-wise. The whole procedure is repeated on shuffled labels, and a
feature is selected only if its importance is larger than the largest importance of any
feature in any shuffle. When the labels are unrelated to the features, anything at all is
selected with probability 1 / (shuffles + 1): 9% for the default of 10 shuffles. That is the
average over thresholds. Ten shuffles give a rough one, the largest of ten draws from a
long-tailed distribution, and a threshold that happens to come out low lets through about twice
as many; more shuffles make it steadier and stricter.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from . import Selection

# Fixed in advance from run time, shuffled labels and planted effects, never from a real label.
MODEL = {
    "learning_rate": 0.05,  # small steps, so that no single tree fitted to noise dominates the prediction
    "max_iter": 300,  # an upper limit; early stopping ends the fit long before it when there is little to learn
    "max_leaf_nodes": 8,  # small trees: a threshold effect needs one split, two features acting together need two
    "max_depth": 3,
    "min_samples_leaf": 50,  # about 1% of the questions: a split cannot isolate a handful of them
    "early_stopping": True,  # on a validation split that scikit-learn takes from the rows it is given to fit
    "validation_fraction": 0.2,
    "n_iter_no_change": 20,
}


def auc(y: np.ndarray, score: np.ndarray) -> float:
    """Probability that a True row scores above a False row, a tie counting one half."""
    y = np.asarray(y, dtype=bool)
    n_true = int(y.sum())
    return float((rankdata(score)[y].sum() - n_true * (n_true + 1) / 2) / (n_true * (len(y) - n_true)))


def split_features(model: HistGradientBoostingClassifier) -> np.ndarray:
    """Indices of the features a fitted model splits on, sorted. Its prediction depends on no other.

    Read from the fitted trees themselves, because scikit-learn has no public accessor for them.
    """
    nodes = np.concatenate([tree.nodes for stage in model._predictors for tree in stage])
    return np.unique(nodes["feature_idx"][nodes["is_leaf"] == 0])


def held_out_importance(model: HistGradientBoostingClassifier, x: np.ndarray, y: np.ndarray, repeats: int = 5,
                        seed: int = 0, features: Iterable[int] | None = None) -> tuple[np.ndarray, float]:
    """Drop in AUC on rows the model was not fitted to when one feature is shuffled: ([p], AUC unshuffled).

    Averaged over ``repeats`` shuffles of the feature's values among the rows. Shuffling a
    feature the model never splits on leaves every prediction as it was, an importance of
    exactly 0, so by default only the features it splits on are computed. ``features`` names
    the ones to compute instead. Every feature has its own random stream, so its value does
    not depend on which other features are computed.
    """
    x = np.array(x, dtype=np.float64)  # one copy in the model's input type, shuffled in place a column at a time
    whole = auc(y, model.decision_function(x))
    importance = np.zeros(x.shape[1])
    for j in split_features(model) if features is None else sorted(set(features)):  # a feature named twice counts once
        rng = np.random.default_rng([seed, j])
        column = x[:, j].copy()
        for _ in range(repeats):
            x[:, j] = rng.permutation(column)
            importance[j] += (whole - auc(y, model.decision_function(x))) / repeats
        x[:, j] = column
    return importance, whole


def _fold(x: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray, seed: int,
          repeats: int) -> tuple[np.ndarray, float, np.ndarray]:
    """Fit on the training rows, measure on the held-out rows: (importance [p], AUC, split-on mask [p]).

    One thread per fold, so that ``n_jobs`` changes the run time and nothing else.
    """
    with threadpool_limits(1, user_api="openmp"):
        model = HistGradientBoostingClassifier(**MODEL, random_state=seed).fit(x[train], y[train])
        importance, whole = held_out_importance(model, x[test], y[test], repeats, seed)
    used = np.zeros(x.shape[1], dtype=bool)
    used[split_features(model)] = True
    return importance, whole, used


def _cross_validate(x: np.ndarray, labelings: list[np.ndarray], seeds: list[int], n_jobs: int, folds: int,
                    repeats: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every fold of every labeling of the same rows, as one pool of jobs.

    Returns importance [labelings, folds, p], AUC [labelings, folds] and split-on mask
    [labelings, folds, p]. A labeling's seed sets its folds, its validation splits and its shuffles.
    """
    jobs = []
    for y, seed in zip(labelings, seeds):
        fold_seeds = np.random.SeedSequence(seed).generate_state(folds)
        splits = StratifiedKFold(folds, shuffle=True, random_state=seed).split(y, y)  # rows are split by label only
        jobs += [(y, train, test, int(s)) for (train, test), s in zip(splits, fold_seeds)]
    done = Parallel(n_jobs=min(n_jobs, len(jobs)))(delayed(_fold)(x, *job, repeats) for job in jobs)
    importance, whole, used = (np.array(part) for part in zip(*done))
    shape = (len(labelings), folds)
    return importance.reshape(*shape, -1), whole.reshape(shape), used.reshape(*shape, -1)


def _settings(folds: int, repeats: int) -> dict:
    return {"folds": folds, "repeats": repeats, "model": MODEL}


def _check_classes(n: int, n_true: int, folds: int) -> None:
    """Every held-out fold needs rows of both classes: without them its AUC is undefined and every score is NaN."""
    if min(n_true, n - n_true) < folds:
        raise ValueError(f"{n_true} True and {n - n_true} False rows: each class needs at least {folds}, one per fold")


def _labels(y: np.ndarray, n: int) -> np.ndarray:
    """``y`` as bool, one per row of the feature matrix.

    The +1 / -1 / 0 of ``components.label`` is refused: read as "not zero" it would compare ties
    with winners. So is a ``y`` of another length: the folds are drawn from ``y``, and a longer
    matrix would be read at its first rows without an error.
    """
    y = np.asarray(y)
    if len(y) != n or (y.dtype != bool and not np.isin(y, (0, 1)).all()):
        raise ValueError("y must be bool, one per row of x: True where the first method of the pair wins, ties removed")
    return y.astype(bool)


def null_threshold(x: np.ndarray, n_true: int, seed: int = 0, n_jobs: int = 8, folds: int = 5, repeats: int = 5,
                   shuffles: int = 10) -> dict:
    """The largest importance that labels unrelated to the features produce: the bar a feature must clear.

    The procedure of ``select`` on ``shuffles`` random labelings with ``n_true`` True among the
    rows of ``x``. The result depends on the feature matrix and the class sizes but on no real
    label, so it can be computed once and passed to ``select`` as ``null`` for every label
    over the same questions. Plain numbers and lists throughout, ready for a result file.
    """
    _check_classes(len(x), n_true, folds)
    rngs = [np.random.default_rng([seed, s]) for s in range(shuffles)]
    labelings = [rng.permutation(np.arange(len(x)) < n_true) for rng in rngs]
    seeds = [int(rng.integers(2**32)) for rng in rngs]
    importance, whole, used = _cross_validate(x, labelings, seeds, n_jobs, folds, repeats)
    mean, used = importance.mean(1), used.any(1)
    return {
        "threshold": float(mean.max()),
        "max": mean.max(1).tolist(),  # per shuffle: the largest importance of any feature
        "sd": float(mean[used].std()),  # spread of the importance of the features that were split on
        "auc": whole.mean(1).tolist(),  # per shuffle: held-out AUC, which scatters around 0.5
        "n_split": used.sum(1).tolist(),  # per shuffle: features split on in at least one fold
        "n": len(x), "p": x.shape[1], "n_true": int(n_true), "seed": seed, "shuffles": shuffles,
        "settings": _settings(folds, repeats),
    }


def _size(n: int, n_true: int) -> float:
    """What the noise of an AUC depends on: under shuffled labels its standard deviation is 1 / sqrt(12 * size)."""
    return n_true * (n - n_true) / n


def _check_null(null: dict, n: int, p: int, n_true: int, settings: dict) -> None:
    """A threshold from other settings or from a sample of another size would calibrate nothing.

    Importances under shuffled labels shrink like 1 / sqrt(size). A null from a sample a quarter
    larger is about a tenth too lenient, small beside the spread between two nulls of ten
    shuffles; one from a sample four times larger is half as high as it should be.
    """
    if null["p"] != p or null["settings"] != settings:
        raise ValueError("the null threshold was computed with other features or other settings")
    if abs(_size(null["n"], null["n_true"]) / _size(n, n_true) - 1) > 0.25:
        raise ValueError(f"the null threshold is for {null['n_true']} True of {null['n']} rows, too far from "
                         f"{n_true} of {n}")


def select(x: np.ndarray, y: np.ndarray, seed: int = 0, n_jobs: int = 8, folds: int = 5, repeats: int = 5,
           null: dict | None = None, null_shuffles: int = 10) -> Selection:
    """Features whose shuffling hurts a boosted-tree model on held-out questions more than chance explains.

    For each of ``folds`` stratified folds the model is fitted on the other folds and every
    feature's importance is measured on the held-out one (``held_out_importance``). ``score``
    is the mean over folds. It has no sign: it says that a feature matters, not in which direction.
    A feature is selected if its score is larger than the largest score of any feature under
    shuffled labels, taken from ``null`` (a result of ``null_threshold`` for this feature matrix
    and these class sizes) or computed here with ``null_shuffles`` shuffles if ``null`` is None.
    A ``null`` from other features or settings, or from a sample more than a quarter larger or
    smaller (``_size``), is refused with a ValueError. So are a ``y`` that is not bool or 0 / 1
    with one value per row (``_labels``) and a class with fewer rows than folds.
    """
    y = _labels(y, len(x))
    _check_classes(len(y), int(y.sum()), folds)
    settings = _settings(folds, repeats)
    if null is None:
        null = null_threshold(x, int(y.sum()), seed, n_jobs, folds, repeats, null_shuffles)
    _check_null(null, len(y), x.shape[1], int(y.sum()), settings)
    importance, whole, used = (part[0] for part in _cross_validate(x, [y], [seed], n_jobs, folds, repeats))
    score = importance.mean(0)
    return Selection(score > null["threshold"], score, {
        "n": len(y), "n_true": int(y.sum()),
        "auc": float(whole.mean()),  # held-out AUC of the model, beside the null's
        "auc_folds": whole.tolist(),
        "threshold": null["threshold"],
        "null": null,
        "importance_sd": importance.std(0),  # [p] across folds
        "split_folds": used.sum(0),  # [p] number of folds whose model split on the feature
        "n_split": int(used.any(0).sum()),
        "settings": {**settings, "seed": seed},
    })
