"""Feature-selection methods for the component analysis (``docs/next_steps.md`` section 4, stage 2).

Three families that fail in different ways (``univariate``, ``sparse``, ``trees``) and the
nested cross-validation that measures how predictable the winner is (``predict``). Every
family has the same shape:

    select(x, y, seed=0, n_jobs=8, **settings) -> Selection

``x`` is [n, p] float32, one row per question and one column per feature (the caller removes
questions whose label is a tie). ``y`` is [n] bool, True where the first method of the pair
wins. Real labels and null labels go through the same call with the same settings.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Selection:
    """What one method says about every feature."""

    selected: np.ndarray  # [p] bool: features kept by the method's rule, which is fixed in advance
    score: np.ndarray  # [p] float: the method's main statistic; signed where a sign exists (+: larger when y is True)
    info: dict = field(default_factory=dict)  # settings, thresholds and further [p] arrays, for the result file
