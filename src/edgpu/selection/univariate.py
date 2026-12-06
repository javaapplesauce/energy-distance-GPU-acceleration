"""One column at a time: does a feature differ between the two groups on its own?

Three tests per feature, because they see different things:

* the standardised mean difference ``d`` with Welch's t-test: a shift of the average;
* the Mann-Whitney AUC, the chance that a y-True row exceeds a y-False row: a shift that
  survives outliers and any monotone rescaling;
* the mutual information between the label and the feature cut into 10 equal-count bins: any
  dependence, including one that is not monotone (both tails against the middle).

Each test is calibrated twice. Benjamini-Hochberg on its p-values bounds the share of false
selections. A family-wise threshold, from labels shuffled 1,000 times, is the value that the
largest statistic over all features stays under in 95% of the shuffles.

Every statistic is a function of sums over the y-True rows, so all labellings (the real one
and every shuffle) come from a few matrix products of the features with a 0/1 label matrix.
The reported values and the shuffle nulls are computed by the same code.
"""

from __future__ import annotations

import numpy as np
from scipy import special, stats
from threadpoolctl import threadpool_limits

from ..components import benjamini_hochberg
from . import Selection

BINS = 10  # equal-count bins of a feature for the mutual information
FAMILYWISE = 0.95  # share of shuffles in which no feature exceeds a family-wise threshold


def _welch(x: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """d, Welch's t and its degrees of freedom, [p, m] each, from the sums of x and x^2 over the True rows."""
    constant = x.max(0) == x.min(0)
    z = x - x.mean(0)
    z /= np.where(constant, 1, z.std(0))  # t and d do not change; the sums of squares below stay well conditioned
    z[:, constant] = 0
    square = z * z
    n_t = labels.sum(0)
    n_f = len(z) - n_t
    s1, s2 = z.T @ labels, square.T @ labels
    mean_t, mean_f = s1 / n_t, (z.sum(0)[:, None] - s1) / n_f
    var_t = ((s2 - n_t * mean_t**2) / (n_t - 1)).clip(0)
    var_f = ((square.sum(0)[:, None] - s2 - n_f * mean_f**2) / (n_f - 1)).clip(0)
    a, b = var_t / n_t, var_f / n_f
    with np.errstate(invalid="ignore", divide="ignore"):
        d = (mean_t - mean_f) / np.sqrt((var_t + var_f) / 2)
        t = (mean_t - mean_f) / np.sqrt(a + b)
        df = (a + b) ** 2 / (a**2 / (n_t - 1) + b**2 / (n_f - 1))
    d[np.isnan(d)] = 0  # a constant feature differs by nothing
    t[np.isnan(t)] = 0
    return d, t, df


def _mann_whitney(ranks: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """AUC and the z-score of its normal approximation, [p, m] each, from the rank sum of the True rows.

    The variance is the exact one of a rank sum under shuffling, which is the usual tie
    correction. The z-score has the continuity correction of ``scipy.stats.mannwhitneyu``.
    """
    n = len(ranks)
    n_t = labels.sum(0)
    n_f = n - n_t
    centred = ranks - (n + 1) / 2
    u = centred.T @ labels  # U minus its mean n_t * n_f / 2
    sd = np.sqrt(n_t * n_f * (centred**2).sum(0)[:, None] / (n * (n - 1)))
    with np.errstate(divide="ignore"):
        z = (np.abs(u) - 0.5) / sd
    return 0.5 + u / (n_t * n_f), z


def _mutual_information(ranks: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mutual information in nats [p, m] of the label and the binned feature, and the bins in use [p].

    A row's bin comes from its mean rank, so tied values share a bin. A feature with many
    ties (half of all questions have no token beyond +-2 in a typical column) leaves bins empty.
    """
    n, p = ranks.shape
    bins = np.floor(BINS * (ranks - 0.5) / n).astype(np.int8)
    n_class = np.stack([labels.sum(0), n - labels.sum(0)])  # [2, m]
    labels32 = labels.astype(np.float32)  # counts up to n are exact in float32
    mi, occupied = np.zeros((p, labels.shape[1])), np.zeros(p, dtype=np.int64)
    for b in range(BINS):
        inside = bins == b
        size = np.count_nonzero(inside, axis=0)[:, None]
        true = (inside.astype(np.float32).T @ labels32).astype(np.float64)
        for count, n_c in zip((true, size - true), n_class):
            mi += special.xlogy(count, count * n / (np.maximum(size, 1) * n_c))
        occupied += size[:, 0] > 0
    return mi.clip(0) / n, occupied  # round-off can leave an exact zero a hair below it


def _tests(x: np.ndarray, labels: np.ndarray, n_jobs: int) -> dict[str, np.ndarray]:
    """Every statistic for every labelling. ``labels`` is [n, m] float64 of 0 and 1, one column per labelling."""
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("features must be finite")
    if min(labels[:, 0].sum(), (1 - labels[:, 0]).sum()) < 2:
        raise ValueError("each group needs at least two rows")
    with threadpool_limits(n_jobs, user_api="blas"):
        ranks = stats.rankdata(x, axis=0)  # mean rank for ties
        d, t, df = _welch(x, labels)
        auc, z = _mann_whitney(ranks, labels)
        mi, occupied = _mutual_information(ranks, labels)
    return {"d": d, "t": t, "df": df, "auc": auc, "z": z, "mi": mi, "occupied": occupied}


def _first_labelling(tests: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The statistics of column 0 with their p-values."""
    s = {k: tests[k][:, 0] for k in ("d", "t", "df", "auc", "z", "mi")}
    # No spread inside either group leaves the degrees of freedom undefined. t is then 0 (a constant
    # feature, p = 1) or infinite (the feature splits the groups exactly, p = 0), whatever they are.
    p_welch = 2 * special.stdtr(np.where(np.isnan(s["df"]), 1, s["df"]), -np.abs(s["t"]))
    p_mw = np.clip(2 * special.ndtr(-s["z"]), 0, 1)
    return {"d": s["d"], "t": s["t"], "p_welch": p_welch, "auc": s["auc"], "p_mw": p_mw, "mi": s["mi"]}


def _groups(y: np.ndarray) -> np.ndarray:
    """``y`` as bool. The +1 / -1 / 0 of ``components.label`` is refused: read as numbers it gives
    wrong statistics without an error, and read as "not zero" it compares ties with winners."""
    y = np.asarray(y)
    if y.dtype != bool and not np.isin(y, (0, 1)).all():
        raise ValueError("y must be bool: True where the first method of the pair wins, ties removed")
    return y.astype(bool)


def statistics(x: np.ndarray, y: np.ndarray, n_jobs: int = 8) -> dict[str, np.ndarray]:
    """The per-feature statistics of one labelling without any shuffles: ``d``, ``t``, ``p_welch``,
    ``auc``, ``p_mw`` and ``mi``, [p] float64 each. For showing a selected feature in every matched
    pair, where only the values are wanted. ``x`` is [n, p], ``y`` is [n] bool.

    ``t`` and ``p_welch`` equal ``scipy.stats.ttest_ind(x[y], x[~y], equal_var=False)``; ``auc`` and
    ``p_mw`` equal ``scipy.stats.mannwhitneyu(x[y], x[~y], method="asymptotic")``, which corrects
    for ties and for continuity.
    """
    return _first_labelling(_tests(x, _groups(y).astype(np.float64)[:, None], n_jobs))


def select(x: np.ndarray, y: np.ndarray, seed: int = 0, n_jobs: int = 8, q: float = 0.05,
           shuffles: int = 1000) -> Selection:
    """Features that pass Benjamini-Hochberg at ``q`` in at least one of the three tests.

    ``x`` is [n, p] float32, ``y`` is [n] bool. ``score`` is d: positive where the feature is
    larger in the y-True rows. ``info`` holds every statistic, the three Benjamini-Hochberg
    masks, the family-wise thresholds from ``shuffles`` seeded label shuffles, and the settings.

    The mutual information takes its p-value from the shuffles: the share of shuffle values that
    are at least as extreme. A feature's own shuffles cannot give a p below 1 / (shuffles + 1),
    too coarse for Benjamini-Hochberg over thousands of features, so the shuffle values of all
    features are pooled, and the smallest possible p is 1 / (shuffles * p + 1): 2.6e-7 for 3,840
    features and 1,000 shuffles. Pooling needs one scale for features with different numbers of
    bins in use, because the same mutual information is rarer with fewer bins. That scale is the
    p-value of the G-test: 2n times the mutual information against chi-square with bins - 1
    degrees of freedom. A constant feature is left out of the pool: its mutual information is 0
    in every shuffle, which would only thin the pool's tail and lower every other feature's p.
    """
    y = _groups(y)
    if shuffles < 1:
        raise ValueError("the thresholds and p_mi need at least one shuffle")
    labels = np.empty((len(y), shuffles + 1))
    labels[:, 0] = y
    labels[:, 1:] = np.random.default_rng(seed).permuted(np.tile(y, (shuffles, 1)), axis=1).T
    tests = _tests(x, labels, n_jobs)
    s = _first_labelling(tests)

    g_test = special.chdtrc(np.maximum(tests["occupied"] - 1, 1)[:, None], 2 * len(y) * tests["mi"])
    null = np.sort(g_test[tests["occupied"] > 1, 1:], axis=None)
    p_mi = (1 + np.searchsorted(null, g_test[:, 0], side="right")) / (1 + null.size)

    # Family-wise: the largest value over all features in each shuffle, and the level 95% of them stay under.
    observed = {"t": np.abs(s["t"]), "auc": np.abs(s["auc"] - 0.5), "mi": s["mi"]}
    largest = {"t": np.abs(tests["t"][:, 1:]).max(0), "auc": np.abs(tests["auc"][:, 1:] - 0.5).max(0),
               "mi": tests["mi"][:, 1:].max(0)}
    familywise = {}
    for k, values in largest.items():
        threshold = float(np.quantile(values, FAMILYWISE))
        familywise[k] = {"threshold": threshold, "n_above": int((observed[k] > threshold).sum())}

    bh = {k: benjamini_hochberg(pv, q) for k, pv in (("welch", s["p_welch"]), ("mw", s["p_mw"]), ("mi", p_mi))}
    info = {
        "settings": {"seed": seed, "q": q, "shuffles": shuffles, "bins": BINS, "familywise_level": FAMILYWISE,
                     "mw_continuity": True},
        "n_true": int(y.sum()), "n_false": int((~y).sum()),
        **s, "p_mi": p_mi, "p_mi_floor": 1 / (1 + null.size), "mi_bins": tests["occupied"],
        "bh_welch": bh["welch"], "bh_mw": bh["mw"], "bh_mi": bh["mi"],
        "familywise": familywise,
    }
    return Selection(selected=bh["welch"] | bh["mw"] | bh["mi"], score=s["d"], info=info)


def token_count_basis(n_tokens: np.ndarray) -> np.ndarray:
    """Covariates [n, 4] float64 for ``residualise``: n, n^2, log n and 1/n, each with mean 0 and
    standard deviation 1.

    A question's maximum, minimum and spread in a column grow with its number of tokens along
    a curve, not a line. The four terms let a least-squares fit follow that curve.
    """
    n = np.asarray(n_tokens, dtype=np.float64)
    basis = np.stack([n, n**2, np.log(n), 1 / n], axis=1)
    basis -= basis.mean(0)
    sd = basis.std(0)
    return basis / np.where(sd > 0, sd, 1)


def residualise(x: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    """What is left of every feature after a least-squares fit on the covariates and an intercept.

    ``x`` is [n, p], ``covariates`` is [n, c] (or [n] for one). Returns [n, p] in the dtype of
    ``x`` (float64 if ``x`` holds integers). The residuals have mean 0 and no linear relation to
    any covariate. Covariates that repeat each other are harmless: the fit uses an orthonormal
    basis of what they span. A feature the fit explains exactly, a constant one for example,
    comes back as exact zeros: its round-off would otherwise be a pattern that follows the
    covariates, which ``select`` finds whenever the label follows them too.

    Only a feature's level is adjusted. Its spread can still depend on a covariate (a short
    question's maximum is noisier than a long one's), and if the label depends on that covariate
    too, the mutual information of ``select`` can still find the feature. The t-test and the AUC
    compare levels and do not.
    """
    x = np.asarray(x)
    design = np.column_stack([np.ones(len(x)), np.asarray(covariates, dtype=np.float64)])
    u, s, _ = np.linalg.svd(design, full_matrices=False)
    tolerance = len(x) * np.finfo(np.float64).eps
    u = u[:, s > s[0] * tolerance]
    x64 = x.astype(np.float64)
    residuals = x64 - u @ (u.T @ x64)
    residuals[:, np.abs(residuals).max(0) <= tolerance * np.abs(x64).max(0)] = 0
    return residuals.astype(x.dtype) if np.issubdtype(x.dtype, np.floating) else residuals
