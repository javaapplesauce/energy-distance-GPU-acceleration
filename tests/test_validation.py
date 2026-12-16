import pytest
import torch

from edgpu.validation import embedding_max_abs_diff


def test_embedding_difference_checks_last_chunk_and_noncontiguous_views():
    left = torch.zeros(19, 6)[:, ::2]
    right = left.clone()
    right[-1, -1] = -7.25
    assert embedding_max_abs_diff(left, right, rows=4) == float((left - right).abs().max())


def test_identical_tensor_needs_no_subtraction():
    class NoArithmetic:
        shape = (3_673_948, 768)
    same = NoArithmetic()
    assert embedding_max_abs_diff(same, same) == 0.0


def test_invalid_comparison_fails():
    with pytest.raises(ValueError):
        embedding_max_abs_diff(torch.zeros(3, 4), torch.zeros(4, 3))
    with pytest.raises(ValueError):
        embedding_max_abs_diff(torch.zeros(3, 4), torch.zeros(3, 4), rows=0)
