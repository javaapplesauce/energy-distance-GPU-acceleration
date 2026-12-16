"""Memory-bounded diagnostics for file-backed embedding tensors."""
from torch import Tensor


def embedding_max_abs_diff(left: Tensor, right: Tensor, rows: int = 4096) -> float:
    """Exact maximum difference, without a corpus-sized temporary tensor."""
    if left.shape != right.shape:
        raise ValueError("embedding shapes differ")
    if rows <= 0:
        raise ValueError("rows must be positive")
    if left is right:
        return 0.0
    maximum = 0.0
    for start in range(0, len(left), rows):
        value = float((left[start:start + rows] - right[start:start + rows]).abs().max())
        maximum = max(maximum, value)
    return maximum
