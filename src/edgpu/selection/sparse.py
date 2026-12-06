from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor

from . import Selection

SEARCH_HALVES = 20
TOL = 1e-4
MAX_ITER = 5000


def half_samples(y: np.ndarray, pairs: int, rng: np.random.Generator) -> np.ndarray:
    member = np.zeros((len(y), 2 * pairs), dtype=bool)
    for k in range(pairs):
        for group in (np.flatnonzero(y), np.flatnonzero(~y)):
            group = rng.permutation(group)
            member[group[: len(group) // 2], 2 * k] = True
        member[:, 2 * k + 1] = ~member[:, 2 * k]
    return member


@dataclass
class _Fits:
    x: Tensor
    y: Tensor
    weight: Tensor
    mean: Tensor
    scale: Tensor
    lipschitz: Tensor

    def take(self, cols: Tensor) -> _Fits:
        return replace(self, weight=self.weight[:, cols], mean=self.mean[:, cols], scale=self.scale[:, cols],
                       lipschitz=self.lipschitz[cols])

    def forward(self, w: Tensor) -> Tensor:
        v = w * self.scale
        used = v.any(1)
        return self.x[:, used] @ v[used] - (self.mean * v).sum(0)

    def backward(self, r: Tensor) -> Tensor:
        return (self.x.T @ r - self.mean * r.sum(0)) * self.scale

    def gradient(self, w: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
        r = self.weight * (torch.sigmoid(self.forward(w) + b) - self.y[:, None])
        return self.backward(r), r.sum(0)


def _prepare(x: Tensor, y: Tensor, member: Tensor, max_iter: int = 1000) -> _Fits:
    weight = member.to(x.dtype) / member.sum(0)
    mean = x.T @ weight
    var = (x * x).T @ weight - mean**2
    fits = _Fits(x, y, weight, mean, torch.where(var > 1e-6, var.rsqrt(), 0.0), torch.empty(0))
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
    step = 1 / fits.lipschitz
    threshold = step * strength * l1_ratio
    damp = 1 / (1 + step * strength * (1 - l1_ratio))
    w_out, b_out, converged = torch.empty_like(w), torch.empty_like(b), torch.zeros(len(b), dtype=torch.bool)
    live = torch.arange(len(b))
    w_ahead, b_ahead, t = w, b, torch.ones_like(step)
    for it in range(1, max_iter + 1):
        g, g0 = fits.gradient(w_ahead, b_ahead)
        u = w_ahead - step * g
        w_new = (u - u.clamp(-threshold, threshold)) * damp
        b_new = b_ahead - step * g0
        pushed, moved = w_new - w_ahead, w_new - w
        done = torch.maximum(pushed.abs().amax(0), (b_new - b_ahead).abs()) <= tol * threshold
        turned = (pushed * moved).sum(0) + (b_new - b_ahead) * (b_new - b) < 0
        t_new = (1 + (1 + 4 * t * t).sqrt()) / 2
        momentum = torch.where(turned, 0.0, (t - 1) / t_new)
        t = torch.where(turned, 1.0, t_new)
        w_ahead, b_ahead = w_new + momentum * moved, b_new + momentum * (b_new - b)
        w, b = w_new, b_new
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
    w, b = torch.zeros_like(fits.mean), torch.zeros_like(fits.lipschitz)
    ratio = torch.full_like(b, l1_ratio)

    def kept(strength: float) -> float:
        nonlocal w, b
        w, b, _, _ = _solve(fits, torch.full_like(b, strength), ratio, w, b)
        return float((w != 0).sum(0).double().mean())

    high = low = float(fits.gradient(w, b)[0].abs().max()) / l1_ratio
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
    started = time.perf_counter()
    x, y = np.asarray(x), np.asarray(y)
    n, p = x.shape
    y = y.astype(bool)
    threads = torch.get_num_threads()
    torch.set_num_threads(n_jobs)
    try:
        xd = torch.from_numpy(np.ascontiguousarray(x)).double()
        sd = xd.std(0, unbiased=False)
        xs = ((xd - xd.mean(0)) / torch.where(sd > 0, sd, 1.0)).float()
        member = half_samples(y, subsamples // 2, np.random.default_rng(seed))
        n_fits = member.shape[1]
        fits = _prepare(xs, torch.from_numpy(y).float(), torch.from_numpy(member))

        search = fits.take(torch.arange(min(SEARCH_HALVES, n_fits)))
        strengths = [_strength(search, r, target) for r in l1_ratios]
        every = fits.take(torch.arange(n_fits).repeat(len(l1_ratios)))
        per_fit = [torch.tensor(v, dtype=xs.dtype).repeat_interleave(n_fits) for v in (strengths, l1_ratios)]
        start = torch.zeros_like(every.mean), torch.zeros_like(every.lipschitz)
        w, _, iterations, converged = _solve(every, *per_fit, *start)
    finally:
        torch.set_num_threads(threads)

    w = w.reshape(p, len(l1_ratios), n_fits).double()
    frequency = (w != 0).double().mean(2).numpy()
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
