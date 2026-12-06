import math

import numpy as np
import pytest

pytest.importorskip("scipy", reason="scipy is in the optional analysis dependency group")
from scipy import stats

from edgpu.selection import univariate as U


@pytest.fixture(scope="module")
def tied():
    """Features with the kinds of ties the real ones have, and unequal groups with unequal spread."""
    rng = np.random.default_rng(0)
    n = 300
    y = rng.random(n) < 0.4
    x = rng.normal(size=(n, 8))
    x[:, 0] += 0.5 * y  # a shift of the mean
    x[:, 1] *= 1 + 2 * y  # a difference in spread only
    x[:, 2] = np.round(x[:, 2], 1)  # many small ties
    x[:, 3] = np.where(rng.random(n) < 0.5, 0, rng.integers(1, 6, n) / rng.integers(6, 30, n))  # half zeros
    x[:, 4] = rng.integers(0, 3, n)  # three values
    x[:, 5] = 7.25  # constant
    x[:, 6] = 1000 + 1e-3 * x[:, 6]  # a large offset
    return x.astype(np.float32), y


def test_statistics_match_scipy(tied):
    x, y = tied
    s = U.statistics(x, y)
    a, b = x[y].astype(np.float64), x[~y].astype(np.float64)
    for j in [0, 1, 2, 3, 4, 6, 7]:
        welch = stats.ttest_ind(a[:, j], b[:, j], equal_var=False)
        mw = stats.mannwhitneyu(a[:, j], b[:, j], method="asymptotic", use_continuity=True)
        assert s["t"][j] == pytest.approx(welch.statistic, rel=1e-8), j
        assert s["p_welch"][j] == pytest.approx(welch.pvalue, rel=1e-8), j
        assert s["auc"][j] == pytest.approx(mw.statistic / (len(a) * len(b)), rel=1e-12), j
        assert s["p_mw"][j] == pytest.approx(mw.pvalue, rel=1e-8), j
        pooled_sd = math.sqrt((a[:, j].var(ddof=1) + b[:, j].var(ddof=1)) / 2)
        assert s["d"][j] == pytest.approx((a[:, j].mean() - b[:, j].mean()) / pooled_sd, rel=1e-8), j
    assert s["p_welch"][0] < 1e-3 and s["d"][0] > 0.3 and s["auc"][0] > 0.55
    # A constant feature says nothing, in every test.
    assert (s["d"][5], s["t"][5], s["p_welch"][5], s["auc"][5], s["p_mw"][5], s["mi"][5]) == (0, 0, 1, 0.5, 1, 0)


def test_a_feature_that_splits_the_groups_exactly_has_p_zero():
    """No spread inside either group: t is infinite and Welch's degrees of freedom are undefined."""
    rng = np.random.default_rng(0)
    y = np.arange(200) < 100
    x = np.column_stack([np.where(y, 0.25, 0.0), rng.normal(size=200)]).astype(np.float32)
    s = U.statistics(x, y)
    assert np.isinf(s["t"][0]) and s["p_welch"][0] == 0 and s["auc"][0] == 1 and s["p_mw"][0] < 1e-30
    info = U.select(x, y, shuffles=50).info
    assert info["bh_welch"][0] and info["bh_mw"][0] and info["bh_mi"][0]


def test_labels_other_than_true_and_false_are_refused(tied):
    """``components.label`` gives +1 / -1 / 0. Taken as numbers these once gave d four times too large."""
    x, y = tied
    signed = np.where(y, -1, 1).astype(np.int8)  # the +1 group is the larger one
    with_ties = np.where(np.arange(len(y)) % 3 == 0, 0, signed)
    for bad in (signed, with_ties):
        with pytest.raises(ValueError, match="bool"):
            U.statistics(x, bad)
        with pytest.raises(ValueError, match="bool"):
            U.select(x, bad, shuffles=5)
    assert U.statistics(x, y.astype(np.int8))["t"] == pytest.approx(U.statistics(x, y)["t"], rel=1e-12)
    with pytest.raises(ValueError, match="shuffle"):
        U.select(x, y, shuffles=0)
    with pytest.raises(ValueError, match="two rows"):
        U.select(x, np.arange(len(y)) < 1, shuffles=5)


def test_mutual_information_matches_a_direct_count():
    x = np.array([[3, 0], [1, 0], [4, 0], [1.5, 0], [5, 2], [9, 0], [2, 6], [6, 0], [5.5, 3], [3.5, 0],
                  [8, 0], [7, 1], [9.5, 0], [2.5, 0], [0, 4], [6.5, 0], [4.5, 5], [8.5, 0], [7.5, 0], [0.5, 7]])
    y = np.array([0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0], dtype=bool)
    n = len(y)

    def direct(bin_of_row):
        total = 0.0
        for b in set(bin_of_row):
            for c in (True, False):
                joint = sum(1 for i in range(n) if bin_of_row[i] == b and y[i] == c) / n
                if joint:
                    total += joint * math.log(joint / (bin_of_row.count(b) / n * sum(y == c) / n))
        return total

    # Column 0 has no ties: ten bins of two rows each, in order of size.
    order = np.argsort(x[:, 0])
    even = [0] * n
    for position, row in enumerate(order):
        even[row] = position // 2
    # Column 1: the 13 zeros share mean rank 7, which lies in bin 3; the other 7 rows keep their own bins.
    zeros = [3 if v == 0 else int(10 * (13 + v - 0.5) / n) for v in x[:, 1]]
    assert sorted(set(zeros)) == [3, 6, 7, 8, 9]

    s = U.select(x, y, shuffles=20)
    assert s.info["mi"] == pytest.approx([direct(even), direct(zeros)], rel=1e-12)
    assert s.info["mi_bins"].tolist() == [10, 5]
    assert U.statistics(x, y)["mi"] == pytest.approx(s.info["mi"], rel=1e-12)


def test_every_shuffle_equals_scipy_on_that_labelling(tied):
    x, y = tied
    rng = np.random.default_rng(1)
    labels = np.stack([rng.permutation(y) for _ in range(5)], axis=1)
    tests = U._tests(x, labels.astype(np.float64), n_jobs=2)
    keep = [0, 1, 2, 3, 4, 6, 7]  # all but the constant feature
    for m in range(labels.shape[1]):
        a, b = x[labels[:, m]][:, keep].astype(np.float64), x[~labels[:, m]][:, keep].astype(np.float64)
        assert tests["t"][keep, m] == pytest.approx(stats.ttest_ind(a, b, equal_var=False).statistic, rel=1e-8)
        u = stats.mannwhitneyu(a, b, method="asymptotic").statistic
        assert tests["auc"][keep, m] == pytest.approx(u / (len(a) * len(b)), rel=1e-12)
        assert tests["mi"][:, m] == pytest.approx(U.statistics(x, labels[:, m])["mi"], rel=1e-12)


@pytest.fixture(scope="module")
def planted():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1200, 60)).astype(np.float32)
    y = rng.random(1200) < 0.5
    x[y, 17] += 0.4
    return x, y


def test_planted_effect_is_recovered_and_shuffled_labels_give_none(planted):
    x, y = planted
    s = U.select(x, y, shuffles=200)
    info = s.info
    assert s.selected[17] and info["bh_welch"][17] and info["bh_mw"][17] and info["bh_mi"][17]
    assert s.score[17] == pytest.approx(0.4, abs=0.12) and np.array_equal(s.score, info["d"])
    assert np.array_equal(s.selected, info["bh_welch"] | info["bh_mw"] | info["bh_mi"])
    # A false discovery rate lets a few of the other 59 through; a family-wise threshold must not.
    assert s.selected.sum() <= 3
    assert {k: v["n_above"] for k, v in info["familywise"].items()} == {"t": 1, "auc": 1, "mi": 1}
    assert (info["n_true"], info["n_false"]) == (int(y.sum()), int((~y).sum()))

    shuffled = np.random.default_rng(5).permutation(y)
    s = U.select(x, shuffled, shuffles=200)
    assert not s.selected.any()
    assert all(v["n_above"] == 0 for v in s.info["familywise"].values())


def test_shuffle_thresholds_are_seeded_and_sit_where_theory_puts_them(planted):
    x, y = planted
    first, again, other = (U.select(x, y, seed=seed, shuffles=300).info for seed in (0, 0, 1))
    for k in ("t", "auc", "mi"):
        assert first["familywise"][k]["threshold"] == again["familywise"][k]["threshold"]
        assert first["familywise"][k]["threshold"] != other["familywise"][k]["threshold"]
    assert np.array_equal(first["p_mi"], again["p_mi"])
    # The largest of 60 independent |t| stays under the two-sided 1 - 0.95^(1/60) point 95% of the time.
    assert first["familywise"]["t"]["threshold"] == pytest.approx(stats.norm.isf((1 - 0.95 ** (1 / 60)) / 2), rel=0.06)
    # 2n * MI is close to chi-square with bins - 1 degrees of freedom, so the pooled shuffle p-value must
    # agree with it, except for the planted feature, which no shuffle value reaches.
    chi2 = stats.chi2.sf(2 * len(y) * first["mi"], df=first["mi_bins"] - 1)
    null = np.arange(60) != 17
    assert np.allclose(np.log(first["p_mi"][null]), np.log(chi2[null]), atol=0.3)
    assert first["p_mi_floor"] == 1 / (300 * 60 + 1) and first["p_mi"][17] == first["p_mi_floor"]


def test_mutual_information_treats_features_with_ties_like_the_others():
    """Half of the features are mostly zero, like the share of a question's tokens beyond +-2, and use fewer bins."""
    rng = np.random.default_rng(0)
    n, p = 2000, 80
    y = rng.random(n) < 0.5
    x = rng.normal(size=(n, p))
    x[:, 40:] = np.where(rng.random((n, 40)) < 0.6, 0, rng.integers(1, 9, (n, 40)) / 20)
    x[:, 50] = np.where(rng.random(n) < np.where(y, 0.45, 0.6), 0, rng.integers(1, 9, n) / 20)  # non-zero more often
    info = U.select(x.astype(np.float32), y, shuffles=200).info
    assert np.all(info["mi_bins"][:40] == 10) and np.all(info["mi_bins"][40:] < 10)
    assert info["bh_mi"][50] and info["bh_mi"].sum() <= 2
    # A mutual information is rarer with fewer bins, and the p-values know it: half the value, smaller p.
    assert info["mi"][41] < 0.6 * info["mi"][0] and info["p_mi"][41] < info["p_mi"][0]
    # Under shuffled labels both kinds of feature fall under p = 0.1 about one time in ten.
    null = U.select(x.astype(np.float32), np.random.default_rng(1).permutation(y), shuffles=200).info
    assert not null["bh_mi"].any()
    under = np.array([(U.select(x.astype(np.float32), np.random.default_rng(s).permutation(y), shuffles=100)
                       .info["p_mi"] < 0.1) for s in range(2, 12)])
    assert under[:, :40].mean() == pytest.approx(0.1, abs=0.04) and under[:, 40:].mean() == pytest.approx(0.1, abs=0.04)


def test_constant_features_stay_out_of_the_pooled_shuffle_null(planted):
    """A constant feature has mutual information 0 in every shuffle. In the pool it made every other p_mi smaller."""
    x, y = planted
    alone = U.select(x, y, shuffles=100).info
    padded = U.select(np.column_stack([x, np.full((len(x), 240), 3.0, dtype=np.float32)]), y, shuffles=100).info
    assert padded["p_mi"][:60] == pytest.approx(alone["p_mi"], rel=1e-12) and np.all(padded["p_mi"][60:] == 1)
    assert padded["p_mi_floor"] == alone["p_mi_floor"] == 1 / (100 * 60 + 1)
    assert not padded["bh_welch"][60:].any() and not padded["bh_mw"][60:].any() and not padded["bh_mi"][60:].any()


def test_residualise_leaves_no_round_off_pattern_and_no_integers():
    rng = np.random.default_rng(0)
    n_tokens = rng.integers(4, 60, 3000)
    basis = U.token_count_basis(n_tokens)
    x = np.column_stack([np.full(3000, 7.25), np.full(3000, 1e-3), rng.normal(size=(3000, 6))]).astype(np.float32)
    x[:, 2] += 0.1 * n_tokens
    r = U.residualise(x, basis)
    # The round-off left of a constant feature follows the covariates, and so did a label about length.
    assert np.all(r[:, :2] == 0) and r[:, 2:].std(0).min() > 0.5
    assert not U.select(r, n_tokens <= 20, shuffles=50).selected[:2].any()
    # Whole-number features keep their fractional residuals.
    counts = rng.integers(0, 9, (3000, 3))
    assert U.residualise(counts, basis) == pytest.approx(U.residualise(counts.astype(np.float64), basis), abs=1e-12)
    assert U.residualise(counts, basis).dtype == np.float64


def test_token_count_basis_and_residualise():
    rng = np.random.default_rng(0)
    n_tokens = rng.integers(4, 60, 1500)
    basis = U.token_count_basis(n_tokens)
    assert basis.shape == (1500, 4)
    assert np.allclose(basis.mean(0), 0, atol=1e-9) and np.allclose(basis.std(0), 1)
    assert np.all(U.token_count_basis(np.full(5, 12)) == 0)

    # Features shaped like the real ones: the maximum, the minimum and the spread of n tokens' values.
    tokens = [rng.normal(size=(n, 10)) for n in n_tokens]
    x = np.concatenate([[t.max(0) for t in tokens], [t.min(0) for t in tokens], [t.std(0) for t in tokens]], axis=1)
    x = x.astype(np.float32)
    r = U.residualise(x, basis)
    assert r.shape == x.shape and r.dtype == x.dtype
    design = np.column_stack([np.ones(1500), basis])
    assert np.allclose(design.T @ r.astype(np.float64), 0, atol=2e-3)
    assert np.allclose(r, x - design @ np.linalg.lstsq(design, x.astype(np.float64), rcond=None)[0], atol=1e-5)
    # A covariate that repeats another one changes nothing, and one covariate may be passed as a vector.
    assert np.allclose(U.residualise(x, np.column_stack([basis, basis[:, 0]])), r, atol=1e-5)
    assert np.allclose(U.residualise(x, n_tokens), x - np.column_stack([np.ones(1500), n_tokens]) @ np.linalg.lstsq(
        np.column_stack([np.ones(1500), n_tokens]), x.astype(np.float64), rcond=None)[0], atol=1e-5)

    # A label that is only about length ("a short question") finds every one of these features.
    y = n_tokens <= 12
    assert U.select(x, y, shuffles=100).selected.all()
    # A straight line in n leaves most of them, because a maximum grows along a curve. The basis leaves no
    # difference in level for the t-test or the AUC to find.
    assert U.select(U.residualise(x, n_tokens), y, shuffles=100).info["bh_welch"].sum() >= 15
    after = U.select(r, y, shuffles=100).info
    assert not after["bh_welch"].any() and not after["bh_mw"].any() and np.abs(after["d"]).max() < 0.15
    # Known limit: short questions still have noisier summaries, and the mutual information sees that spread.
    assert after["bh_mi"].any()
