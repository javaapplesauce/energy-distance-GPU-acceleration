import json

import numpy as np
import pytest

pytest.importorskip("sklearn", reason="scikit-learn is in the optional analysis dependency group")
from scipy import stats
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_info

from edgpu.selection import predict as P

COLUMNS, SUMMARIES = 20, 3
JOBS = 5


def noise(n, columns, summaries, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, columns * summaries)).astype(np.float32)
    return x, rng.choice(np.array([-1, 0, 1], dtype=np.int8), n, p=[0.4, 0.2, 0.4])


@pytest.fixture(scope="module")
def planted():
    x, y = noise(700, COLUMNS, SUMMARIES, seed=1)
    x[:, 7] += 0.8 * (y > 0)
    x[:, 2 * COLUMNS + 7] -= 0.5 * (y > 0)
    return x, y


@pytest.fixture(scope="module")
def planted_cv(planted):
    return P.nested_cv(*planted, ks=(1, 5, None), group=COLUMNS, repeats=1, n_jobs=JOBS)


def test_noise_is_chance(monkeypatch):
    monkeypatch.setattr(P, "BOOTSTRAP", 20)
    columns, summaries = 200, 5
    x, y = noise(2000, columns, summaries, seed=0)
    honest = P.nested_cv(x, y, group=columns, repeats=1, n_jobs=JOBS)
    assert [row["k"] for row in honest["by_k"]] == [1, 2, 5, 10, 20, 50, None]
    for row in honest["by_k"]:
        assert abs(row["auc"] - 0.5) < 0.04 and abs(row["auc_folds"] - 0.5) < 0.04, row["k"]

    labelled = y != 0
    order = P._ranked_columns(x[labelled], y[labelled] > 0, columns)
    for k in (10, 20):
        chosen_on_all_rows = P._features_of(order[:k], columns, x.shape[1])
        leaky = P.nested_cv(x[:, chosen_on_all_rows], y, ks=(None,), group=k, repeats=1, n_jobs=JOBS)["by_k"][0]["auc"]
        honest_auc = next(row["auc"] for row in honest["by_k"] if row["k"] == k)
        assert leaky > 0.54 and leaky > honest_auc + 0.05, k


def test_planted_signal_is_recovered(planted, planted_cv):
    x, y = planted
    one, five, everything = planted_cv["by_k"]
    assert one["auc"] > 0.7 and one["ci"][0] < one["auc"] < one["ci"][1] and one["ci"][0] > 0.65
    assert one["kept"][7] == 1 and sum(one["kept"]) == 1
    assert five["kept"][7] == 1 and sum(five["kept"]) == pytest.approx(5)
    assert everything["kept"] == [1.0] * COLUMNS
    assert all(len(row["auc_repeats"]) == 1 and np.shape(row["strengths"]) == (1, 5) for row in planted_cv["by_k"])
    assert all(set(np.ravel(row["strengths"])) <= set(P.STRENGTHS) for row in planted_cv["by_k"])
    assert all(row["auc_folds"] > 0.65 for row in planted_cv["by_k"])
    assert P.choose_k(planted_cv) == max(planted_cv["by_k"], key=lambda row: row["auc"])["k"]
    assert planted_cv["n_train"] == planted_cv["n_eval"] == int((y != 0).sum())
    json.dumps(planted_cv["by_k"])


def test_fit_and_score(planted, planted_cv):
    x, y = planted
    fold = planted_cv["fold"]
    assert fold.shape == (1, len(y)) and sorted(set(fold[0])) == [0, 1, 2, 3, 4]
    for f in (0, 3):
        held = fold[0] == f
        for k in (1, 5, None):
            model = P.fit(x[~held], y[~held], k, group=COLUMNS, seed=np.random.SeedSequence(0, spawn_key=(0, f)))
            model = json.loads(json.dumps(model))
            assert np.allclose(P.score(model, x[held]), planted_cv["scores"][k][held], rtol=0, atol=1e-9)


def test_fit_objective(planted):
    x, y = planted
    model = P.fit(x, y, k=2, group=COLUMNS)
    assert model["columns"][0] == 7 and model["k"] == 2 and model["group"] == COLUMNS
    column_two = model["columns"][1]
    assert model["features"] == sorted(s * COLUMNS + j for s in range(SUMMARIES) for j in (7, column_two))
    assert model["strength"] == P.STRENGTHS[int(np.argmax(model["cv_auc"]))] and max(model["cv_auc"]) > 0.7

    rows = y != 0
    z = (x[rows][:, model["features"]] - np.array(model["mean"])) / np.array(model["sd"])
    assert np.allclose(z.mean(0), 0, atol=1e-6) and np.allclose(z.std(0), 1, atol=1e-6)
    w, m = np.array(model["coef"]), len(model["features"])
    residual = 1 / (1 + np.exp(-(z @ w + model["intercept"]))) - (y[rows] > 0)
    assert np.abs(z.T @ residual + model["strength"] * m * w).max() < 1e-2
    assert abs(residual.sum()) < 1e-2
    scores = P.score(model, x[rows])
    assert np.allclose(scores, z @ w / model["scale"]) and abs(scores.mean()) < 1e-6 and scores.std() == pytest.approx(1)


def test_zero_labels_left_out(planted):
    x, y = planted
    garbled = x.copy()
    garbled[y == 0] = 100.0
    a, b = P.fit(x, y, k=1, group=COLUMNS), P.fit(garbled, y, k=1, group=COLUMNS)
    assert a == b == P.fit(x[y != 0], y[y != 0], k=1, group=COLUMNS)
    with pytest.raises(ValueError):
        P.fit(x, y > 0, k=1, group=COLUMNS)

    rng = np.random.default_rng(5)
    y_train = np.where(rng.random(len(y)) < 1 / 3, y, 0).astype(np.int8)
    cv = P.nested_cv(x, y_train, ks=(1,), group=COLUMNS, repeats=1, y_eval=y, n_jobs=JOBS)
    assert cv["n_train"] == int((y_train != 0).sum()) < cv["n_eval"] == int((y != 0).sum())
    assert cv["by_k"][0]["auc"] > 0.7
    judged = y != 0
    assert cv["by_k"][0]["auc"] == pytest.approx(P.auc(cv["scores"][1][judged], y[judged] > 0))
    flipped = P.nested_cv(x, y_train, ks=(1,), group=COLUMNS, repeats=1, y_eval=-y, n_jobs=JOBS)
    assert flipped["by_k"][0]["auc"] == pytest.approx(1 - cv["by_k"][0]["auc"])
    assert np.array_equal(flipped["scores"][1], cv["scores"][1])


def test_seed_and_jobs(planted, planted_cv):
    x, y = planted
    alone = P.nested_cv(x, y, ks=(5,), group=COLUMNS, repeats=1, n_jobs=1)
    assert alone["by_k"] == [planted_cv["by_k"][1]] and np.array_equal(alone["scores"][5], planted_cv["scores"][5])
    assert np.array_equal(alone["fold"], planted_cv["fold"])
    other = P.nested_cv(x, y, ks=(1,), group=COLUMNS, repeats=2, seed=1, n_jobs=JOBS)
    assert other["fold"].shape == (2, len(y)) and not np.array_equal(other["fold"][0], other["fold"][1])
    assert not np.array_equal(other["fold"][0], planted_cv["fold"][0])
    assert len(other["by_k"][0]["auc_repeats"]) == 2 and np.shape(other["by_k"][0]["strengths"]) == (2, 5)
    assert other["by_k"][0]["kept"][7] == 1


def test_held_out_rows_are_scored_on_one_thread(planted, monkeypatch):
    x, y = planted
    threads, score = [], P.score
    monkeypatch.setattr(P, "score", lambda model, rows: threads.append(threadpool_info()) or score(model, rows))
    P._held_out(x, y, np.arange(len(y)) % 5 == 0, [1], COLUMNS, 0)
    assert len(threads) == 1 and all(pool["num_threads"] == 1 for pool in threads[0])


def test_without_groups_every_feature_is_used():
    rng = np.random.default_rng(2)
    y = rng.choice(np.array([-1, 1], dtype=np.int8), 800)
    x = (rng.standard_normal(800) + 0.6 * (y > 0)).astype(np.float32)[:, None]
    cv = P.nested_cv(x, y, ks=(1, 2, 5), group=None, repeats=1, n_jobs=JOBS)
    assert [row["k"] for row in cv["by_k"]] == [None] and list(cv["scores"]) == [None]
    assert cv["by_k"][0]["kept"] == [1.0]
    assert cv["by_k"][0]["auc"] == pytest.approx(P.auc(x[:, 0], y > 0), abs=0.01)
    model = P.fit(x, y, k=3, group=None)
    assert model["k"] is None and model["group"] is None and model["features"] == [0] and model["coef"][0] > 0


def test_choose_k():
    curve = lambda *pairs: {"by_k": [{"k": k, "auc": a} for k, a in pairs]}
    assert P.choose_k(curve((1, 0.55), (5, 0.58), (20, 0.57), (None, 0.56))) == 5
    assert P.choose_k(curve((1, 0.55), (5, 0.58), (20, 0.58), (None, 0.58))) == 5
    assert P.choose_k(curve((None, 0.58), (20, 0.58))) == 20
    assert P.choose_k(curve((1, 0.50), (None, 0.58))) is None


def test_column_ranking():
    rng = np.random.default_rng(4)
    x = (rng.standard_normal((300, 12)) * rng.uniform(0.5, 3, 12)).astype(np.float32)
    pos = rng.random(300) < 0.4
    x[pos, 0] *= 3
    x[:, 5] = 2.0
    t = P._welch_t(x, pos)
    varying = np.delete(x, 5, axis=1).astype(np.float64)
    want = stats.ttest_ind(varying[pos], varying[~pos], equal_var=False).statistic
    assert t[5] == 0 and np.allclose(np.delete(t, 5), want)
    by_column = np.abs(t).reshape(3, 4).max(0)
    assert P._ranked_columns(x, pos, 4).tolist() == np.argsort(-by_column).tolist()
    assert P._features_of(np.array([3, 1]), 4, 12).tolist() == [1, 3, 5, 7, 9, 11]
    z, mean, sd = P._standardised(x, np.array([4, 5]))
    assert np.all(z[:, 1] == 0) and sd[1] == 1 and np.isfinite(z).all()

    x[:, 9] = np.where(pos, -1.0, 2.0)
    t = P._welch_t(x, pos)
    assert t[9] == -np.inf and t[5] == 0 and np.allclose(np.delete(t, [5, 9]), np.delete(want, 8))
    assert P._ranked_columns(x, pos, 4)[0] == 1


def test_folds_and_auc():
    rng = np.random.default_rng(6)
    y = rng.choice(np.array([-1, 0, 1], dtype=np.int8), 503, p=[0.3, 0.2, 0.5])
    fold = P._fold_ids(y, 5, rng)
    for value in (-1, 0, 1):
        counts = np.bincount(fold[y == value], minlength=5)
        assert counts.max() - counts.min() <= 1
    assert np.bincount(fold).max() - np.bincount(fold).min() <= 1

    scores, pos = rng.integers(0, 20, 400).astype(np.float64), rng.random(400) < 0.3
    assert P.auc(scores, pos) == pytest.approx(roc_auc_score(pos, scores))
    rows = rng.integers(0, 400, (7, 400))
    want = [roc_auc_score(pos[r], scores[r]) for r in rows]
    assert np.allclose(P._resampled_aucs(scores, pos, rows), want)

    low, high = P.auc_interval(scores, pos, seed=3)
    assert low < P.auc(scores, pos) < high and [low, high] == P.auc_interval(scores, pos, seed=3)
    n_pos = int(pos.sum())
    assert high - low == pytest.approx(2 * 1.96 * np.sqrt(401 / (12 * n_pos * (400 - n_pos))), rel=0.15)
