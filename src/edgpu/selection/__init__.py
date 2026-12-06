from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import rankdata


def auc(scores: np.ndarray, pos: np.ndarray) -> float:
    pos = np.asarray(pos, dtype=bool)
    n_pos = int(pos.sum())
    return float((rankdata(scores)[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (len(pos) - n_pos)))


@dataclass
class Selection:
    selected: np.ndarray
    score: np.ndarray
    info: dict = field(default_factory=dict)
