"""All columns together, sparse: stability selection of L1 and elastic-net logistic regression.

Family 2 of stage 2 in ``docs/next_steps.md`` section 4. A penalised logistic regression
looks at every feature at once and keeps a few, so a feature that only repeats another one
is dropped. Which few it keeps is unstable when the signal is faint, so the fit is repeated
on random halves of the questions and a feature counts only if most halves keep it
(Meinshausen and Buhlmann 2010, with the complementary pairs of Shah and Samworth 2013).

One fit, on a half-sample with n rows whose features z are standardised inside that half:

    minimise over w, b:   (1/n) sum_i logloss(y_i, z_i . w + b) + strength * (a * |w|_1 + (1 - a)/2 * |w|_2^2)

with a = l1_ratio. In scikit-learn's ``LogisticRegression`` this is ``C = 1 / (n * strength)``.

Every fit of a call uses rows of the same matrix, so all of them are solved together: one
iteration of proximal gradient descent with momentum (FISTA) for a thousand fits is two
matrix products. scikit-learn's saga solver took 24 to 56 s for one such fit (2,965 rows,
3,840 features). This solver gives the same coefficients for the thousand fits of a call in
1 to 2.5 minutes on 8 threads, and several times longer when other jobs share the cores.

When effects are as faint as the ones this was built for, coefficients are a few hundredths
per standard deviation. The ridge part of the penalty is then small beside the L1 part, and
l1_ratio 0.5 keeps nearly the same features as the lasso (frequencies correlated above 0.99
on the base-encoder test features).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor

from . import Selection

SEARCH_HALVES = 20  # half-samples on which the penalty strength is found
TOL = 1e-4  # a fit has converged when no coefficient is pushed harder than this fraction of the L1 threshold
MAX_ITER = 5000


def half_samples(y: np.ndarray, pairs: int, rng: np.random.Generator) -> np.ndarray:
    """Complementary pairs of half-samples, [n, 2 * pairs] bool. Columns 2k and 2k + 1 split the
    rows into two halves that each hold half of the True rows and half of the False rows."""
    member = np.zeros((len(y), 2 * pairs), dtype=bool)
    for k in range(pairs):
        for group in (np.flatnonzero(y), np.flatnonzero(~y)):
            group = rng.permutation(group)
            member[group[: len(group) // 2], 2 * k] = True
        member[:, 2 * k + 1] = ~member[:, 2 * k]
    return member


@dataclass
class _Fits:
    """A batch of B fits on half-samples of one matrix, and the matrix products they share.

    A feature is standardised inside each half by folding that half's mean and standard
    deviation into the two products, so no half is ever copied out of ``x``.
    """

    x: Tensor  # [n, p] the whole sample
    y: Tensor  # [n] 0 or 1
    weight: Tensor  # [n, B] 1/n_c on the rows of fit c, 0 on the other rows
    mean: Tensor  # [p, B] of each feature inside each half
    scale: Tensor  # [p, B] 1 / standard deviation; 0 for a feature that is constant in a half, which is never kept
    lipschitz: Tensor  # [B] bound on the curvature of each fit's loss; the solver's step is its inverse

    def take(self, cols: Tensor) -> _Fits:
        """The fits that ``cols`` (indices or a mask) picks, repeated if it says so."""
        return replace(self, weight=self.weight[:, cols], mean=self.mean[:, cols], scale=self.scale[:, cols],
                       lipschitz=self.lipschitz[cols])

    def forward(self, w: Tensor) -> Tensor:
        """z @ w for every fit: [p, B] coefficients of standardised features -> [n, B]."""
        v = w * self.scale
        used = v.any(1)  # a feature with coefficient zero in every fit needs no column of x
        return self.x[:, used] @ v[used] - (self.mean * v).sum(0)

    def backward(self, r: Tensor) -> Tensor:
        """z' @ r for every fit: [n, B], zero outside each fit's rows -> [p, B]."""
        return (self.x.T @ r - self.mean * r.sum(0)) * self.scale

    def gradient(self, w: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
        """Gradient of the mean log loss in the coefficients [p, B] and in the intercept [B]."""
        r = self.weight * (torch.sigmoid(self.forward(w) + b) - self.y[:, None])
        return self.backward(r), r.sum(0)


def _prepare(x: Tensor, y: Tensor, member: Tensor, max_iter: int = 1000) -> _Fits:
    """Fits for the half-samples in the columns of ``member`` [n, B] bool."""
    weight = member.to(x.dtype) / member.sum(0)
    mean = x.T @ weight
    var = (x * x).T @ weight - mean**2
    fits = _Fits(x, y, weight, mean, torch.where(var > 1e-6, var.rsqrt(), 0.0), torch.empty(0))
    # The logistic loss curves at most a quarter as much as z'z/n. Its largest eigenvalue comes
    # from power iteration, which approaches it from below; the 5% on top covers what is left.
    u = torch.full_like(mean, len(mean) ** -0.5)
    top = torch.zeros(mean.shape[1], dtype=x.dtype)
    for _ in range(max_iter):
        u = fits.backward(weight * fits.forward(u))
        last, top = top, torch.linalg.vector_norm(u, dim=0)
        u = u / top
        if ((top - last) <= 1e-5 * top).all():
            break
    fits.lipschitz = 1.05 * top / 4
    return fits


def _solve(fits: _Fits, strength: Tensor, l1_ratio: Tensor, w: Tensor, b: Tensor,
           tol: float = TOL, max_iter: int = MAX_ITER) -> tuple[Tensor, Tensor, int, Tensor]:
    """FISTA with restarts for every fit at once, from the start values ``w`` [p, B] and ``b`` [B].

    ``strength`` and ``l1_ratio`` are [B]. Returns the coefficients, the intercepts, the
    iterations of the slowest fit, and which fits converged. A coefficient that leaves the
    model is exactly zero, which is what the selection counts.
    """
    step = 1 / fits.lipschitz
    threshold = step * strength * l1_ratio
    damp = 1 / (1 + step * strength * (1 - l1_ratio))
    w_out, b_out, converged = torch.empty_like(w), torch.empty_like(b), torch.zeros(len(b), dtype=torch.bool)
    live = torch.arange(len(b))  # the fits still in the batch
    w_ahead, b_ahead, t = w, b, torch.ones_like(step)
    for it in range(1, max_iter + 1):
        g, g0 = fits.gradient(w_ahead, b_ahead)
        u = w_ahead - step * g
        w_new = (u - u.clamp(-threshold, threshold)) * damp  # soft threshold, then the ridge part's shrinkage
        b_new = b_ahead - step * g0
        pushed, moved = w_new - w_ahead, w_new - w
        done = torch.maximum(pushed.abs().amax(0), (b_new - b_ahead).abs()) <= tol * threshold
        # Momentum is dropped for a fit whose step turned against its last move (O'Donoghue and Candes 2015).
        turned = (pushed * moved).sum(0) + (b_new - b_ahead) * (b_new - b) < 0
        t_new = (1 + (1 + 4 * t * t).sqrt()) / 2
        momentum = torch.where(turned, 0.0, (t - 1) / t_new)
        t = torch.where(turned, 1.0, t_new)
        w_ahead, b_ahead = w_new + momentum * moved, b_new + momentum * (b_new - b)
        w, b = w_new, b_new
        # Converged fits leave the batch, an eighth of it at a time, so the slowest fits do not pay for the rest.
        leave = done if it < max_iter else torch.ones_like(done)
        if 8 * int(leave.sum()) >= len(leave):
            w_out[:, live[leave]], b_out[live[leave]], converged[live[leave]] = w[:, leave], b[leave], done[leave]
            if leave.all():
                break
            stay = ~leave
            live, fits = live[stay], fits.take(stay)
            w, b, w_ahead, b_ahead, t, step, threshold, damp = (
                v[..., stay] for v in (w, b, w_ahead, b_ahead, t, step, threshold, damp))
    return w_out, b_out, it, converged


def _strength(fits: _Fits, l1_ratio: float, target: float, steps: int = 40) -> float:
    """The penalty strength at which the given fits keep ``target`` features on average.

    Bisection on the logarithm of the strength. It looks only at how many features are
    kept, never at which, so it cannot favour particular features.
    """
    w, b = torch.zeros_like(fits.mean), torch.zeros_like(fits.lipschitz)
    ratio = torch.full_like(b, l1_ratio)

    def kept(strength: float) -> float:
        nonlocal w, b  # each solve starts from the last one's answer
        w, b, _, _ = _solve(fits, torch.full_like(b, strength), ratio, w, b)
        return float((w != 0).sum(0).double().mean())

    high = low = float(fits.gradient(w, b)[0].abs().max()) / l1_ratio  # above this strength nothing is kept
    for _ in range(steps):
        if kept(low) >= target:
            break
        high, low = low, low / 2
    else:
        raise ValueError(f"no penalty strength keeps {target} features")
    for _ in range(steps):
        middle = (low * high) ** 0.5
        n_kept = kept(middle)
        if abs(n_kept - target) <= 0.5:
            break
        low, high = (middle, high) if n_kept > target else (low, middle)
    return middle


def select(x: np.ndarray, y: np.ndarray, seed: int = 0, n_jobs: int = 8, subsamples: int = 500,
           threshold: float = 0.6, target: int = 30, l1_ratios: tuple[float, ...] = (1.0, 0.5)) -> Selection:
    """Stability selection: how often a sparse logistic regression on a random half keeps each feature.

    ``x`` [n, p], ``y`` [n] bool. ``subsamples`` / 2 complementary pairs of half-samples are
    drawn, stratified by ``y``. For each ``l1_ratio`` (1 is the lasso; less is the elastic
    net, which tends to keep correlated features together) one penalty strength is set for
    the whole call so that a fit keeps about ``target`` features, and every half-sample is
    fitted at that strength. A feature is selected if at least ``threshold`` of the
    half-samples keep it under at least one ``l1_ratio``. Its score is the larger of its
    frequencies, with the sign of its mean coefficient. ``n_jobs`` is the number of threads.

    ``info`` holds, in dicts keyed by ``str(float(l1_ratio))``: ``frequency`` and ``coef``
    ([p] each; the coefficient is per standard deviation of the feature, averaged over all
    half-samples with zeros counted), ``strength``, ``q_hat`` (features kept per fit, on
    average) and ``bound``: Meinshausen and Buhlmann's limit on the expected number of
    falsely selected features, q_hat^2 / ((2 * threshold - 1) * p), for that ``l1_ratio``
    alone. ``bound_union`` is their sum, the limit for ``selected``.

    Refused with a ValueError, because the fits are then undefined and the search for the
    penalty strength runs for hours instead of failing: a ``y`` that is not bool or 0 / 1 (the
    +1 / -1 / 0 of ``components.label`` read as "not zero" is one class), a class with fewer
    than two rows (a half would hold none of it), features that are not finite, and a
    ``target`` that a half-sample has too few rows to reach.
    """
    started = time.perf_counter()
    x, y = np.asarray(x), np.asarray(y)
    n, p = x.shape
    if len(y) != n or (y.dtype != bool and not np.isin(y, (0, 1)).all()):
        raise ValueError("y must be bool, one per row of x: True where the first method of the pair wins, ties removed")
    y = y.astype(bool)
    if min(y.sum(), n - y.sum()) < 2:
        raise ValueError("each class needs at least two rows, one for each half of a split")
    if not np.isfinite(x).all():
        raise ValueError("features must be finite")
    most = min(p, y.sum() // 2 + (n - y.sum()) // 2)  # an L1 fit keeps fewer features than its half has rows
    if not 0 < target < most:
        raise ValueError(f"target must be between 1 and {most - 1}: below the features and the rows of a half-sample")
    if not all(0 < r <= 1 for r in l1_ratios):
        raise ValueError("every l1_ratio must be above 0 and at most 1: without an L1 part no feature is dropped")
    if subsamples < 2:
        raise ValueError("subsamples must be at least 2: one split of the rows into two halves")
    if not 0.5 < threshold <= 1:
        raise ValueError("threshold must be above 0.5 and at most 1: the limit on false selections is undefined below")
    threads = torch.get_num_threads()
    torch.set_num_threads(n_jobs)
    try:
        # Standardising over all rows first only keeps the float32 sums accurate; each half is standardised again.
        xd = torch.from_numpy(np.ascontiguousarray(x)).double()
        sd = xd.std(0, unbiased=False)
        xs = ((xd - xd.mean(0)) / torch.where(sd > 0, sd, 1.0)).float()
        member = half_samples(y, subsamples // 2, np.random.default_rng(seed))
        n_fits = member.shape[1]
        fits = _prepare(xs, torch.from_numpy(y).float(), torch.from_numpy(member))

        search = fits.take(torch.arange(min(SEARCH_HALVES, n_fits)))
        strengths = [_strength(search, r, target) for r in l1_ratios]
        every = fits.take(torch.arange(n_fits).repeat(len(l1_ratios)))  # all half-samples, once per l1_ratio
        per_fit = [torch.tensor(v, dtype=xs.dtype).repeat_interleave(n_fits) for v in (strengths, l1_ratios)]
        start = torch.zeros_like(every.mean), torch.zeros_like(every.lipschitz)
        w, _, iterations, converged = _solve(every, *per_fit, *start)
    finally:
        torch.set_num_threads(threads)

    w = w.reshape(p, len(l1_ratios), n_fits).double()
    frequency = (w != 0).double().mean(2).numpy()  # [p, l1_ratios]
    coef = w.mean(2).numpy()
    q_hat = frequency.sum(0)
    bound = q_hat**2 / ((2 * threshold - 1) * p)
    best = frequency.argmax(1)
    keys = [str(float(r)) for r in l1_ratios]
    info = {
        "method": "stability selection of penalised logistic regression on complementary half-samples",
        "settings": {"seed": seed, "subsamples": n_fits, "threshold": threshold, "target": target,
                     "l1_ratios": [float(r) for r in l1_ratios], "search_halves": min(SEARCH_HALVES, n_fits),
                     "tol": TOL, "max_iter": MAX_ITER},
        "n": n,
        "p": p,
        "frequency": {k: frequency[:, i] for i, k in enumerate(keys)},
        "coef": {k: coef[:, i] for i, k in enumerate(keys)},
        "strength": dict(zip(keys, map(float, strengths))),
        "q_hat": dict(zip(keys, map(float, q_hat))),
        "bound": dict(zip(keys, map(float, bound))),
        "bound_union": float(bound.sum()),
        "iterations": iterations,
        "not_converged": int((~converged).sum()),
        "seconds": time.perf_counter() - started,
    }
    rows = np.arange(p)
    return Selection(selected=(frequency >= threshold).any(1), score=frequency[rows, best] * np.sign(coef[rows, best]),
                     info=info)
