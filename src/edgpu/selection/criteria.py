from __future__ import annotations

import numpy as np


def columns(mask: np.ndarray, group: int) -> np.ndarray:
    return np.asarray(mask).reshape(-1, group).any(0)


def funnel(real: list[np.ndarray], pooled_d: np.ndarray, pair_d: np.ndarray, null: list[np.ndarray],
           residualised: list[np.ndarray]) -> dict[str, np.ndarray]:
    two = np.sum(real, 0) >= 2
    same_sign = (pooled_d != 0) & (np.sign(pair_d) == np.sign(pooled_d)).all(0)
    no_null = ~np.any(null, 0) if len(null) else np.ones_like(two)
    still = np.sum(residualised, 0) >= 2
    return {"two_families": two, "same_sign": same_sign, "no_null": no_null, "token_count": still,
            "reported": two & same_sign & no_null & still}


def differences(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = np.asarray(y, dtype=np.float64).reshape(len(x), -1)
    x = x.astype(np.float64) - x.mean(0, dtype=np.float64)
    n1, n0 = labels.sum(0), (1 - labels).sum(0)
    s1, q1 = x.T @ labels, (x * x).T @ labels
    s0, q0 = -s1, (x * x).sum(0)[:, None] - q1
    m1, m0 = s1 / n1, s0 / n0
    v1, v0 = (q1 - n1 * m1**2) / (n1 - 1), (q0 - n0 * m0**2) / (n0 - 1)
    e1, e0 = v1 / n1, v0 / n0
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.nan_to_num((m1 - m0) / np.sqrt((v1 + v0) / 2))
        t = np.nan_to_num((m1 - m0) / np.sqrt(e1 + e0))
        dof = np.nan_to_num((e1 + e0) ** 2 / (e1**2 / (n1 - 1) + e0**2 / (n0 - 1)), nan=1.0)
    squeeze = (lambda a: a[:, 0]) if np.ndim(y) == 1 else (lambda a: a)
    return squeeze(d), squeeze(t), squeeze(dof)


def pattern_agreement(x_a: np.ndarray, y_a: np.ndarray, d_b: np.ndarray, shuffles: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    observed = float(np.corrcoef(differences(x_a, y_a)[0], d_b)[0, 1])
    shuffled = np.stack([rng.permutation(y_a) for _ in range(shuffles)], 1)
    centred = differences(x_a, shuffled)[0]
    centred = centred - centred.mean(0)
    b = d_b - d_b.mean()
    null = centred.T @ b / (np.linalg.norm(centred, axis=0) * np.linalg.norm(b))
    return {"r": observed, "shuffle_sd": float(null.std()), "shuffle_95th_percentile": float(np.percentile(null, 95)),
            "shuffle_max_abs": float(np.abs(null).max()), "p_shuffle": float((1 + (null >= observed).sum()) / (1 + shuffles))}
