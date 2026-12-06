import numpy as np
import pytest
import torch

pytest.importorskip("sklearn", reason="scikit-learn is in the optional analysis dependency group")
from sklearn.linear_model import LogisticRegression

from edgpu.selection import sparse as S

TRUE = [3, 17, 41]  # the planted features


@pytest.fixture(autouse=True)
def two_threads():
    """The matrices here are tiny; more threads only add overhead."""
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(threads)


def correlated(rng, n, p):
    """Columns that share three hidden factors and have very different offsets and scales."""
    x = rng.standard_normal((n, p)) + 0.3 * rng.standard_normal((n, 3)) @ rng.standard_normal((3, p))
    return x * rng.uniform(0.1, 10, p) + rng.uniform(-5, 5, p)


@pytest.fixture(scope="module")
def planted():
    """600 rows, 80 features, of which three shift the odds of y."""
    rng = np.random.default_rng(0)
    x = correlated(rng, 600, 80)
    z = (x - x.mean(0)) / x.std(0)
    y = rng.random(600) < 1 / (1 + np.exp(-(z[:, TRUE] @ np.array([1.5, -1.5, 1.5]))))
    return x.astype(np.float32), y


def test_half_samples_are_complementary_and_stratified():
    y = np.random.default_rng(1).random(101) < 0.3
    member = S.half_samples(y, 4, np.random.default_rng(2))
    assert member.shape == (101, 8)
    assert (member[:, 0::2] ^ member[:, 1::2]).all()  # every row is in exactly one half of each pair
    assert set(member[y].sum(0)) <= {y.sum() // 2, y.sum() - y.sum() // 2}
    assert set(member[~y].sum(0)) <= {(~y).sum() // 2, (~y).sum() - (~y).sum() // 2}
    assert len({tuple(c) for c in member.T}) == 8


def test_products_standardise_inside_each_half():
    rng = np.random.default_rng(3)
    x = torch.from_numpy(correlated(rng, 60, 7))
    x[:, 5] = 2.0  # a constant feature must drop out, not divide by zero
    y = torch.from_numpy(rng.random(60) < 0.5).double()
    member = torch.from_numpy(S.half_samples(y.numpy() > 0, 2, rng))
    fits = S._prepare(x, y, member)
    w, b = torch.from_numpy(rng.standard_normal((7, 4))), torch.from_numpy(rng.standard_normal(4))
    g, g0 = fits.gradient(w, b)
    for c in range(4):
        rows = member[:, c]
        z = (x[rows] - x[rows].mean(0)) / x[rows].std(0, unbiased=False)
        z[:, 5] = 0
        assert torch.allclose(fits.forward(w)[rows, c], z @ w[:, c])
        r = (torch.sigmoid(z @ w[:, c] + b[c]) - y[rows]) / rows.sum()
        assert torch.allclose(g[:, c], z.T @ r) and torch.allclose(g0[c], r.sum())
        top = torch.linalg.eigvalsh(z.T @ z / rows.sum())[-1]
        assert top / 4 <= fits.lipschitz[c] <= 1.06 * top / 4  # the step size is safe and not wastefully small


@pytest.mark.parametrize("dtype,tol,atol", [(torch.float64, 1e-7, 1e-6), (torch.float32, 1e-5, 2e-5)])
def test_solver_matches_scikit_learn(planted, dtype, tol, atol):
    x, y = planted[0][:300, :40].astype(np.float64), planted[1][:300]
    member = S.half_samples(y, 2, np.random.default_rng(4))
    fits = S._prepare(torch.from_numpy((x - x.mean(0)) / x.std(0)).to(dtype), torch.from_numpy(y).to(dtype),
                      torch.from_numpy(member)).take(torch.arange(4).repeat(2))
    strength = torch.tensor([0.04] * 4 + [0.08] * 4, dtype=dtype)
    l1_ratio = torch.tensor([1.0] * 4 + [0.5] * 4, dtype=dtype)
    start = torch.zeros(40, 8, dtype=dtype), torch.zeros(8, dtype=dtype)
    w, b, _, converged = S._solve(fits, strength, l1_ratio, *start, tol=tol)
    assert converged.all()
    for c in range(8):
        rows = member[:, c % 4]
        z = (x[rows] - x[rows].mean(0)) / x[rows].std(0)
        want = LogisticRegression(l1_ratio=float(l1_ratio[c]), C=1 / (rows.sum() * float(strength[c])), solver="saga",
                                  tol=1e-10, max_iter=100_000).fit(z, y[rows])
        got = w[:, c].numpy()
        assert 3 <= (got != 0).sum() < 40
        assert np.array_equal(got != 0, want.coef_[0] != 0)
        assert np.abs(got - want.coef_[0]).max() < atol and abs(float(b[c]) - want.intercept_[0]) < atol


def test_solver_does_not_depend_on_the_batch(planted):
    """Fits leave the batch as they converge; a fit must end the same alone as among others."""
    x, y = torch.from_numpy(planted[0][:, :30]).double(), torch.from_numpy(planted[1]).double()
    member = torch.from_numpy(S.half_samples(planted[1], 10, np.random.default_rng(5)))
    fits = S._prepare((x - x.mean(0)) / x.std(0), y, member)

    def solve(some: S._Fits, **kw):
        k = len(some.lipschitz)
        start = torch.zeros(30, k, dtype=torch.float64), torch.zeros(k, dtype=torch.float64)
        return S._solve(some, torch.full_like(start[1], 0.03), torch.ones_like(start[1]), *start, **kw)

    together, _, iterations, converged = solve(fits)
    assert converged.all()
    for c in (0, 7, 19):
        assert torch.allclose(solve(fits.take(torch.tensor([c])))[0][:, 0], together[:, c], atol=1e-5)
    stopped = solve(fits, max_iter=3)
    assert iterations > 3 and stopped[2] == 3 and not stopped[3].any() and torch.isfinite(stopped[0]).all()


def test_planted_features_are_recovered(planted):
    x, y = planted
    got = S.select(x, y, seed=0, n_jobs=2, subsamples=100, target=3)
    info = got.info
    assert got.selected.nonzero()[0].tolist() == TRUE
    assert np.sign(got.score[TRUE]).tolist() == [1, -1, 1]
    others = np.setdiff1d(np.arange(80), TRUE)
    for key in ("1.0", "0.5"):
        assert info["frequency"][key][TRUE].min() > 0.9 and info["frequency"][key][others].max() < 0.2
        assert np.isclose(info["q_hat"][key], info["frequency"][key].sum()) and abs(info["q_hat"][key] - 3) < 1
        assert np.isclose(info["bound"][key], info["q_hat"][key] ** 2 / (0.2 * 80))
        assert np.sign(info["coef"][key][TRUE]).tolist() == [1, -1, 1]
    assert np.allclose(np.abs(got.score), np.maximum(info["frequency"]["1.0"], info["frequency"]["0.5"]))
    assert np.isclose(info["bound_union"], info["bound"]["1.0"] + info["bound"]["0.5"])
    assert info["not_converged"] == 0 and info["settings"]["subsamples"] == 100
    assert info["strength"]["0.5"] > info["strength"]["1.0"] > 0


def test_offsets_and_scales_of_the_features_do_not_matter(planted):
    x, y = planted
    kw = dict(seed=1, n_jobs=2, subsamples=40, target=3, l1_ratios=(1.0,))
    a, b = S.select(x, y, **kw), S.select(x * 3 - 7, y, **kw)
    assert np.abs(a.info["frequency"]["1.0"] - b.info["frequency"]["1.0"]).max() <= 0.05
    assert np.array_equal(a.selected, b.selected)


def test_shuffled_labels_select_nothing():
    """With 200 features and 2 kept per fit, the limit on false selections is far below one."""
    x = correlated(np.random.default_rng(6), 400, 200).astype(np.float32)
    for seed in range(3):
        got = S.select(x, np.random.default_rng(seed).random(400) < 0.5, seed=seed, n_jobs=2, subsamples=100, target=2)
        assert not got.selected.any()
        assert got.info["bound_union"] < 0.5


def test_selected_is_the_threshold_reached_under_at_least_one_l1_ratio(planted):
    x, y = planted
    kw = dict(seed=0, n_jobs=2, subsamples=20, target=10, l1_ratios=(1.0, 0.2))
    frequency = S.select(x, y, **kw).info["frequency"]
    low, high = np.minimum(*frequency.values()), np.maximum(*frequency.values())
    j = int(np.argmax((high > 0.5) * (high - low)))  # kept far more often under one l1_ratio than under the other
    assert low[j] < high[j] and high[j] > 0.5
    got = S.select(x, y, threshold=float(high[j]), **kw)
    assert got.selected[j]  # exactly at the threshold, and under one l1_ratio only
    assert np.array_equal(got.selected, high >= high[j])


def test_select_equals_a_plain_scikit_learn_loop(planted):
    """The whole call, not only the solver: the half-samples, each strength with its l1_ratio, the count per feature."""
    x, y = planted[0][:300, :40], planted[1][:300]
    got = S.select(x, y, seed=7, n_jobs=2, subsamples=8, target=4)
    member = S.half_samples(y, 4, np.random.default_rng(7))
    for key in ("1.0", "0.5"):
        coef = []
        for rows in member.T:
            z = x[rows].astype(np.float64)
            z = (z - z.mean(0)) / z.std(0)
            fit = LogisticRegression(l1_ratio=float(key), C=1 / (rows.sum() * got.info["strength"][key]), solver="saga",
                                     tol=1e-9, max_iter=100_000).fit(z, y[rows])
            coef.append(fit.coef_[0])
        coef = np.array(coef)
        assert np.abs((coef != 0).mean(0) - got.info["frequency"][key]).max() <= 1 / 8  # at most one fit apart
        assert np.abs(coef.mean(0) - got.info["coef"][key]).max() < 1e-4


def test_settings_are_checked(planted):
    x, y = planted
    with pytest.raises(ValueError):
        S.select(x, y, target=80)
    with pytest.raises(ValueError):  # halves of 30 rows cannot keep 40 features; the search used to end far off target
        S.select(x[:60], y[:60], target=40)
    with pytest.raises(ValueError):
        S.select(x, y, l1_ratios=(1.0, 0.0))
    with pytest.raises(ValueError):
        S.select(x, y, subsamples=1)
    for threshold in (0.5, 0.4, 1.1):  # the limit on false selections would be infinite, negative, or never reached
        with pytest.raises(ValueError):
            S.select(x, y, threshold=threshold)


def test_inputs_that_cannot_be_fitted_are_refused(planted):
    """Labels that are not 0 / 1, a single class and a NaN used to keep the solver running for hours, not fail."""
    x, y = planted
    kw = dict(n_jobs=2, subsamples=4, target=3)
    one_row = np.zeros(600, dtype=bool)
    one_row[0] = True
    not_finite = x.copy()
    not_finite[5, 9] = np.nan
    refused = [(x, np.where(y, 1, -1)),  # the +1 / -1 of components.label: every row would count as True
               (x, np.ones(600, dtype=bool)), (x, one_row),  # a half without one of the classes
               (x, y[:300]), (not_finite, y)]
    for features, labels in refused:
        with pytest.raises(ValueError):
            S.select(features, labels, **kw)
    assert np.array_equal(S.select(x, y.astype(int), **kw).score, S.select(x, y, **kw).score)  # 0 / 1 is the same label
