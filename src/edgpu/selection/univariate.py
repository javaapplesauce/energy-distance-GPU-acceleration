from __future__ import annotations

import numpy as np
from scipy import special, stats
from threadpoolctl import threadpool_limits

from ..components import benjamini_hochberg
from . import Selection

BINS = 10
FAMILYWISE = 0.95


def _welch(x: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    constant = x.max(0) == x.min(0)
    z = x - x.mean(0)
    z /= np.where(constant, 1, z.std(0))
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
    d[np.isnan(d)] = 0
    t[np.isnan(t)] = 0
    return d, t, df


def _mann_whitney(ranks: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(ranks)
    n_t = labels.sum(0)
    n_f = n - n_t
    centred = ranks - (n + 1) / 2
    u = centred.T @ labels
    sd = np.sqrt(n_t * n_f * (centred**2).sum(0)[:, None] / (n * (n - 1)))
    with np.errstate(divide="ignore"):
        z = (np.abs(u) - 0.5) / sd
    return 0.5 + u / (n_t * n_f), z


def _mutual_information(ranks: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, p = ranks.shape
    bins = np.floor(BINS * (ranks - 0.5) / n).astype(np.int8)
    n_class = np.stack([labels.sum(0), n - labels.sum(0)])
    labels32 = labels.astype(np.float32)
    mi, occupied = np.zeros((p, labels.shape[1])), np.zeros(p, dtype=np.int64)
    for b in range(BINS):
        inside = bins == b
        size = np.count_nonzero(inside, axis=0)[:, None]
        true = (inside.astype(np.float32).T @ labels32).astype(np.float64)
        for count, n_c in zip((true, size - true), n_class):
            mi += special.xlogy(count, count * n / (np.maximum(size, 1) * n_c))
        occupied += size[:, 0] > 0
    return mi.clip(0) / n, occupied


def _tests(x: np.ndarray, labels: np.ndarray, n_jobs: int) -> dict[str, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    with threadpool_limits(n_jobs, user_api="blas"):
        ranks = stats.rankdata(x, axis=0)
        d, t, df = _welch(x, labels)
        auc, z = _mann_whitney(ranks, labels)
        mi, occupied = _mutual_information(ranks, labels)
    return {"d": d, "t": t, "df": df, "auc": auc, "z": z, "mi": mi, "occupied": occupied}


def _first_labelling(tests: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    s = {k: tests[k][:, 0] for k in ("d", "t", "df", "auc", "z", "mi")}
    p_welch = 2 * special.stdtr(np.where(np.isnan(s["df"]), 1, s["df"]), -np.abs(s["t"]))
    p_mw = np.clip(2 * special.ndtr(-s["z"]), 0, 1)
    return {"d": s["d"], "t": s["t"], "p_welch": p_welch, "auc": s["auc"], "p_mw": p_mw, "mi": s["mi"]}


def select(x: np.ndarray, y: np.ndarray, seed: int = 0, n_jobs: int = 8, q: float = 0.05,
           shuffles: int = 1000) -> Selection:
    y = np.asarray(y).astype(bool)
    labels = np.empty((len(y), shuffles + 1))
    labels[:, 0] = y
    labels[:, 1:] = np.random.default_rng(seed).permuted(np.tile(y, (shuffles, 1)), axis=1).T
    tests = _tests(x, labels, n_jobs)
    s = _first_labelling(tests)

    g_test = special.chdtrc(np.maximum(tests["occupied"] - 1, 1)[:, None], 2 * len(y) * tests["mi"])
    null = np.sort(g_test[tests["occupied"] > 1, 1:], axis=None)
    p_mi = (1 + np.searchsorted(null, g_test[:, 0], side="right")) / (1 + null.size)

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
    n = np.asarray(n_tokens, dtype=np.float64)
    basis = np.stack([n, n**2, np.log(n), 1 / n], axis=1)
    basis -= basis.mean(0)
    sd = basis.std(0)
    return basis / np.where(sd > 0, sd, 1)


def residualise(x: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    design = np.column_stack([np.ones(len(x)), np.asarray(covariates, dtype=np.float64)])
    u, s, _ = np.linalg.svd(design, full_matrices=False)
    tolerance = len(x) * np.finfo(np.float64).eps
    u = u[:, s > s[0] * tolerance]
    x64 = x.astype(np.float64)
    residuals = x64 - u @ (u.T @ x64)
    residuals[:, np.abs(residuals).max(0) <= tolerance * np.abs(x64).max(0)] = 0
    return residuals.astype(x.dtype) if np.issubdtype(x.dtype, np.floating) else residuals
