import numpy as np
import pytest

stats = pytest.importorskip("scipy.stats", reason="scipy is in the optional analysis dependency group")

from edgpu.selection.criteria import columns, differences, funnel, pattern_agreement


def test_funnel_applies_each_condition():
    t, f = True, False
    #            0  1  2  3  4  5
    real = [np.array([t, t, t, t, t, f]), np.array([t, t, t, t, f, f]), np.array([f, f, f, t, f, t])]
    pooled_d = np.array([0.2, 0.2, -0.2, 0.2, 0.2, 0.2])
    pair_d = np.array([[0.1, 0.3, -0.1, 0.1, 0.1, 0.1], [0.3, -0.1, -0.3, 0.2, 0.1, 0.1]])
    null = [np.array([f, f, f, t, f, f]), np.zeros(6, bool)]
    resid = [np.array([t, t, f, t, t, t]), np.array([t, t, t, t, t, t])]
    got = funnel(real, pooled_d, pair_d, null, resid)
    assert got["two_families"].tolist() == [t, t, t, t, f, f]
    assert got["same_sign"].tolist() == [t, f, t, t, t, t]  # feature 1 flips in the second pair
    assert got["no_null"].tolist() == [t, t, t, f, t, t]  # feature 3 is picked for a null label
    assert got["token_count"].tolist() == [t, t, f, t, t, t]  # feature 2 does not survive the regression
    assert got["reported"].tolist() == [t, f, f, f, f, f]


def test_columns_take_any_summary():
    mask = np.zeros(15, bool)  # 5 summaries x 3 columns
    mask[[1, 3 * 3 + 2]] = True
    assert columns(mask, 3).tolist() == [False, True, True]


def test_differences_match_scipy_for_one_labelling_and_for_many():
    rng = np.random.default_rng(0)
    x = (rng.normal(size=(300, 7)) * [1, 5, 0.1, 1, 1, 1, 1] + [0, 100, -3, 0, 0, 0, 0]).astype(np.float32)
    x[:, 6] = 2.5  # a constant feature gives 0, not NaN
    ys = rng.random((300, 4)) < [0.5, 0.3, 0.7, 0.5]
    d, t, dof = differences(x, ys)
    assert d.shape == (7, 4)
    for k in range(4):
        a, b = x[ys[:, k]].astype(np.float64), x[~ys[:, k]].astype(np.float64)
        want = stats.ttest_ind(a[:, :6], b[:, :6], equal_var=False)
        assert np.allclose(t[:6, k], want.statistic, rtol=1e-8) and np.allclose(dof[:6, k], want.df, rtol=1e-8)
        pooled = np.sqrt((a[:, :6].var(0, ddof=1) + b[:, :6].var(0, ddof=1)) / 2)
        assert np.allclose(d[:6, k], (a[:, :6].mean(0) - b[:, :6].mean(0)) / pooled, rtol=1e-8)
        assert d[6, k] == 0 and t[6, k] == 0
    one = differences(x, ys[:, 0])
    assert one[0].shape == (7,) and np.allclose(one[0], d[:, 0])


def test_pattern_agreement_separates_a_shared_pattern_from_none():
    rng = np.random.default_rng(1)
    shift = rng.normal(size=40) * 0.3
    y_a, y_b = rng.random(800) < 0.5, rng.random(800) < 0.5
    x_a, x_b = rng.normal(size=(800, 40)) + np.outer(y_a, shift), rng.normal(size=(800, 40)) + np.outer(y_b, shift)
    d_b = differences(x_b, y_b)[0]
    shared = pattern_agreement(x_a, y_a, d_b, shuffles=200)
    assert shared["r"] > 0.7 and shared["p_shuffle"] < 0.01
    none = pattern_agreement(x_a, rng.permutation(y_a), d_b, shuffles=200)
    assert abs(none["r"]) < 3 * none["shuffle_sd"] + 0.05
