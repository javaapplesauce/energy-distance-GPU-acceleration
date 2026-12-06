"""How predictable is the winner from a question's features? (``docs/next_steps.md`` section 4, stage 2)

One recipe, applied to one set of training questions:

1. rank the columns by the largest |Welch t| among their features and keep the top k;
2. standardise the kept features with the training mean and standard deviation;
3. fit an L2-regularised logistic regression whose strength is picked by a 3-fold
   cross-validation inside the training questions, which repeats steps 1 and 2 in every fold;
4. divide the fitted score by its standard deviation over the training questions.

``nested_cv`` runs the recipe on the training part of every outer fold and scores the questions
that were held out, so nothing about a scored question enters the ranking, the standardisation
or the choice of strength. ``fit`` runs the same recipe on every labelled question and returns a
plain dict that can be written to disk, frozen, and applied to new questions with ``score``.

A **column** is one of the 768 output dimensions and owns ``p // group`` features, one per
summary: features ``{s * group + j}`` belong to column j. A **strength** s is the L2 penalty
per kept feature: with m features kept the fit minimises
``sum_i log(1 + exp(-y_i (w.z_i + b))) + 0.5 * s * m * |w|^2`` over the standardised features z.
Scaling by m lets one grid serve 5 features and 3,840.

The strength is picked by AUC, not by log loss. With effects planted under a shuffled label,
log loss chose strong penalties once 250 or more features were kept, because a weak penalty
makes the log-odds far too confident, and it then missed effects that the weak penalties
ranked well (held-out AUC 0.52 to 0.54 where 0.63 to 0.68 was available). Step 4 follows from
that: log-odds fitted with different strengths are on different scales, and held-out scores
are pooled over folds and averaged over repeats.
"""

from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

# Strongest first, so that each fit starts from a smoother one. The weakest is where the time goes: one
# decade further nearly doubled it, for 0.01 to 0.03 more AUC on effects planted under a shuffled label when
# all columns were kept and nothing when 50 were.
STRENGTHS = (1e3, 1e2, 1e1, 1e0, 1e-1, 1e-2)
INNER_FOLDS = 3
BOOTSTRAP = 1000
MAX_ITER = 5000
TOL = 1e-6  # scikit-learn's default of 1e-4 leaves the held-out scores off by up to 3% of their spread


def _labels(y) -> np.ndarray:
    """Labels as an array. Refuses the True/False coding of the selection methods: False would mean "left out" here."""
    y = np.asarray(y)
    if y.dtype == bool or not np.isin(y, (-1, 0, 1)).all():
        raise ValueError("labels must be +1, -1, or 0 for rows to leave out")
    return y


def _stream(seed: int, *key: int) -> np.random.SeedSequence:
    """An independent random stream for each use of one seed: key (r,) draws the outer folds of
    repeat r and key (r, f) the inner folds of its fold f. Plain tuples would not do: numpy
    treats (seed, 0) and seed as the same stream."""
    return np.random.SeedSequence(seed, spawn_key=key)


def _fold_ids(labels: np.ndarray, folds: int, rng: np.random.Generator) -> np.ndarray:
    """A random fold for every row, with the same share of each label value in every fold.

    Equal shares give every model the same balance of winners to learn from and every fold
    the same number to be judged on.
    """
    fold = np.empty(len(labels), dtype=np.int64)
    start = 0
    for value in np.unique(labels):
        rows = rng.permutation(np.nonzero(labels == value)[0])
        fold[rows] = (start + np.arange(len(rows))) % folds
        start += len(rows)
    return fold


def _welch_t(x: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Welch's t of every feature between the rows where ``pos`` is True and the others, [p] float64.

    A feature that is constant in the training rows gets 0, so it is ranked last. One that is constant
    inside each group but differs between them separates them perfectly and gets +-inf, as in scipy.
    """
    a, b = x[pos], x[~pos]
    diff = a.mean(0, dtype=np.float64) - b.mean(0, dtype=np.float64)
    var = a.var(0, dtype=np.float64, ddof=1) / len(a) + b.var(0, dtype=np.float64, ddof=1) / len(b)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = diff / np.sqrt(var)
    return np.where(np.isnan(t), 0.0, t)


def _ranked_columns(x: np.ndarray, pos: np.ndarray, group: int) -> np.ndarray:
    """Columns ordered by the largest |Welch t| among their features, best first."""
    return np.argsort(-np.abs(_welch_t(x, pos)).reshape(-1, group).max(0), kind="stable")


def _features_of(columns: np.ndarray, group: int, p: int) -> np.ndarray:
    """Indices of the features that a set of columns owns, ascending."""
    return (np.arange(0, p, group)[:, None] + np.sort(columns)).ravel()


def _standardised(x: np.ndarray, features: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kept features with mean 0 and standard deviation 1, float64, and the two statistics."""
    z = x[:, features].astype(np.float64)
    mean, sd = z.mean(0), z.std(0)
    sd[sd == 0] = 1.0  # a constant feature becomes all zeros
    return (z - mean) / sd, mean, sd


def _logistic_path(z: np.ndarray, pos: np.ndarray, strengths: tuple[float, ...]):
    """One fit per strength, each started from the previous solution. Yields (coefficients, intercept)."""
    model = LogisticRegression(warm_start=True, max_iter=MAX_ITER, tol=TOL)
    for strength in strengths:
        model.set_params(C=1.0 / (strength * z.shape[1])).fit(z, pos)
        yield model.coef_[0].copy(), float(model.intercept_[0])


def _recipe(x: np.ndarray, y: np.ndarray, ks, group: int | None, seed) -> list[dict]:
    """The recipe on the rows with y != 0, for several k at once. Returns one model per k.

    The ks share the ranking and the inner folds, so the model for one k does not depend on
    which other ks are asked for. One BLAS thread, so the result does not depend on the machine's load.
    """
    with threadpool_limits(limits=1):
        x, pos = x[y != 0], y[y != 0] > 0
        if min(pos.sum(), (~pos).sum()) < INNER_FOLDS:  # an inner fold would have no AUC to pick a strength by
            raise ValueError(f"need {INNER_FOLDS} training rows of each label, got {pos.sum()} and {(~pos).sum()}")
        p = x.shape[1]
        width = group or p  # without columns, every feature stands alone
        inner = _fold_ids(pos, INNER_FOLDS, np.random.default_rng(seed))
        cv_auc = np.zeros((len(ks), len(STRENGTHS)))  # held-out AUC, averaged over the inner folds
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
            strength = STRENGTHS[int(np.argmax(cv_auc[i]))]  # a tie goes to the stronger penalty
            coef, intercept = next(_logistic_path(z, pos, (strength,)))
            models.append({
                "k": k, "group": group, "strength": strength, "columns": columns.tolist(),
                "features": features.tolist(), "mean": mean.tolist(), "sd": sd.tolist(),
                "coef": coef.tolist(), "intercept": intercept, "scale": float((z @ coef).std()) or 1.0,
                "cv_auc": cv_auc[i].tolist(), "n_train": int(len(pos)),
            })
        return models


def fit(x: np.ndarray, y: np.ndarray, k: int | None, group: int | None = 768, seed=0) -> dict:
    """The recipe trained on every row with y != 0, as a JSON-serialisable dict for ``score``.

    ``x`` [n, p] float32; ``y`` [n] with +1, -1, and 0 for rows to leave out. ``k`` columns are
    kept (None = all); ``group=None`` means there are no columns and every feature is used.
    ``seed`` draws the inner folds that pick the strength: anything ``np.random.default_rng`` takes.

    Keys: ``k``, ``group``, ``strength`` (the grid value chosen), ``columns`` (kept, best
    first), ``features`` (their feature indices, ascending), ``mean`` and ``sd`` (of the kept
    features over the training rows), ``coef`` (one per kept feature) and ``intercept`` (the
    logistic regression on the standardised features), ``scale`` (the standard deviation of
    its log-odds over the training rows), ``cv_auc`` (mean inner held-out AUC for each of
    ``STRENGTHS``), ``n_train``.
    """
    return _recipe(x, _labels(y), [k if group else None], group, seed)[0]


def score(model: dict, x: np.ndarray) -> np.ndarray:
    """Score of every row of ``x`` [n, p] under a model from ``fit``, [n] float64; higher means +1 is likelier.

    The unit is the standard deviation of the model's scores over its training rows, whose
    mean is 0, so that scores of models fitted with different strengths can be pooled and
    averaged. The log-odds are ``score * model["scale"] + model["intercept"]``; they are too
    confident when the strength chosen is weak.
    """
    z = (x[:, model["features"]] - np.asarray(model["mean"])) / np.asarray(model["sd"])
    return z @ np.asarray(model["coef"]) / model["scale"]


def _held_out(x: np.ndarray, y: np.ndarray, held: np.ndarray, ks, group: int | None,
              seed) -> tuple[np.ndarray, list[float], list[list[int]]]:
    """Train on the rows outside ``held`` and score those inside, one model per k.

    Returns the scores [ks, held rows], the strength chosen and the columns kept for each k.
    """
    models = _recipe(x[~held], y[~held], ks, group, seed)
    x_held = x[held]
    with threadpool_limits(limits=1):  # as in the fit: a product split over threads differs in its last digits
        scores = np.stack([score(m, x_held) for m in models])
    return scores, [m["strength"] for m in models], [m["columns"] for m in models]


def _mask(pos) -> np.ndarray:
    """``pos`` as a True/False array. Refuses 0/1 and +1/-1 labels: as an index they would pick rows 0, 1
    and the last one instead of masking, and the AUC would be a wrong number, not an error."""
    pos = np.asarray(pos)
    if pos.dtype != bool:
        raise ValueError("pos must be True/False, for example y > 0")
    return pos


def auc(scores: np.ndarray, pos: np.ndarray) -> float:
    """Probability that a row where ``pos`` is True scores above one where it is False; ties count half."""
    pos = _mask(pos)
    n_pos = int(pos.sum())
    return float((rankdata(scores)[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (len(pos) - n_pos)))


def _resampled_aucs(scores: np.ndarray, pos: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """AUC of every bootstrap resample; ``rows`` [B, n] are the row indices drawn."""
    ranks, drawn = rankdata(scores[rows], axis=1), pos[rows]
    n_pos = drawn.sum(1)
    return ((ranks * drawn).sum(1) - n_pos * (n_pos + 1) / 2) / (n_pos * (rows.shape[1] - n_pos))


def auc_interval(scores: np.ndarray, pos: np.ndarray, seed=0) -> list[float]:
    """95% bootstrap interval of ``auc`` over rows, [low, high], from 1,000 seeded resamples.

    The resamples depend only on the seed and the number of rows, so two sets of scores for
    the same questions get the same ones. The scores are taken as given: the interval says how
    much the AUC depends on which questions were asked, not on which model was fitted.
    """
    pos = _mask(pos)
    rows = np.random.default_rng(seed).integers(0, len(pos), (BOOTSTRAP, len(pos)))
    low, high = np.percentile(_resampled_aucs(scores, pos, rows), [2.5, 97.5])
    return [float(low), float(high)]


def nested_cv(x: np.ndarray, y: np.ndarray, ks=(1, 2, 5, 10, 20, 50, None), group: int | None = 768,
              folds: int = 5, repeats: int = 3, seed: int = 0, y_eval: np.ndarray | None = None,
              n_jobs: int = 8) -> dict:
    """Cross-validated AUC of the recipe as a function of how many columns are kept.

    ``x`` [n, p] float32 holds every question. ``y`` [n] is +1 / -1 for the questions to train
    on and 0 for those to leave out of training. ``y_eval`` (same coding, default ``y``) is what
    the held-out scores are judged against, on its non-zero rows; training on one label and
    judging on another tests whether a result carries over to other models and other questions.
    ``ks`` are the numbers of columns kept (None = all). With ``group=None`` there are no
    columns, every feature is used and ``ks`` is ignored (the one result has k = None).

    Every question is held out once per repeat, whatever its labels. Folds have equal shares
    of the three values of ``y``. Fold f of repeat r is scored by
    ``fit(x[train], y[train], k, group, seed=np.random.SeedSequence(seed, spawn_key=(r, f)))``.
    Runs ``n_jobs`` processes with one thread each.

    Judge an AUC against the same call on shuffled and null labels, not against ``ci`` alone.
    ``ci`` takes the held-out scores as given, so it leaves out the luck of the fits. Over
    labels with nothing to find (200 sets of noise, 96 shuffles on 500 of the real features)
    ``auc`` averaged 0.497 to 0.501 but varied 1.3 to 1.6 times as much as ``ci`` implies, and
    ``ci`` lay wholly above 0.5 for 6 to 13% of them where 2.5% is nominal. ``auc_folds``
    averaged 0.498 to 0.501 with 0.7 to 0.9 of the spread of ``auc``.

    Returns a dict:
      ``by_k``      one dict per k, in the order of ``ks``, of plain Python values:
                    ``k``; ``auc`` of the scores averaged over repeats; ``ci`` [low, high], the
                    95% bootstrap interval over questions (the same 1,000 resamples for every k);
                    ``auc_repeats``, one per repeat; ``auc_folds``, the mean of the folds * repeats
                    AUCs taken inside one fold each; ``strengths`` [repeats][folds], the grid
                    values chosen; ``kept`` [columns], the share of the folds * repeats fits
                    that kept each column (with ``group=None``: each feature, all 1.0)
      ``scores``    {k: [n] float64}, every question's held-out ``score``, averaged over repeats
      ``fold``      [repeats, n] int, the fold that held each question out
      ``n_train``, ``n_eval``   rows with y != 0, rows with y_eval != 0
      ``settings``  group, folds, repeats, seed, and the module's grid and fold counts
    """
    y = _labels(y)
    y_eval = y if y_eval is None else _labels(y_eval)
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
    """The k with the highest cross-validated AUC. A tie goes to the smaller k, and None (all
    columns) counts as the largest, so the frozen classifier's k is a rule and not a judgement."""
    best = max(cv_result["by_k"], key=lambda row: (row["auc"], -(np.inf if row["k"] is None else row["k"])))
    return best["k"]
