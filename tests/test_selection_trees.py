import numpy as np
import pytest

pytest.importorskip("sklearn", reason="scikit-learn is in the optional analysis dependency group")
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from edgpu.selection import trees

N, P, PLANTED = 1200, 12, 7
SMALL = dict(n_jobs=1, folds=3, repeats=2)


@pytest.fixture(scope="module")
def x():
    return np.random.default_rng(0).standard_normal((N, P)).astype(np.float32)


@pytest.fixture(scope="module")
def y(x):
    top = x[:, PLANTED] >= np.quantile(x[:, PLANTED], 0.9)
    return np.random.default_rng(1).random(N) < np.where(top, 0.9, 0.5)


@pytest.fixture(scope="module")
def null(x, y):
    return trees.null_threshold(x, int(y.sum()), seed=0, shuffles=6, **SMALL)


@pytest.fixture(scope="module")
def planted(x, y, null):
    return trees.select(x, y, seed=0, null=null, **SMALL)


def test_auc_counts_ties_as_half():
    rng = np.random.default_rng(2)
    labels, score = rng.random(200) < 0.4, rng.integers(0, 5, 200).astype(float)
    assert trees.auc(score, labels) == pytest.approx(roc_auc_score(labels, score), abs=1e-12)


def test_planted_threshold_effect_is_selected(planted, null):
    assert planted.selected.tolist() == [j == PLANTED for j in range(P)]
    assert planted.score.argmax() == PLANTED and planted.score[PLANTED] > 2 * null["threshold"]
    assert planted.info["auc"] > 0.55 and planted.info["split_folds"][PLANTED] == SMALL["folds"]
    assert planted.info["threshold"] == null["threshold"] == max(null["max"])


def test_nothing_is_selected_with_shuffled_labels(x, y, null):
    got = trees.select(x, np.random.default_rng(3).permutation(y), seed=0, null=null, **SMALL)
    assert not got.selected.any()
    assert abs(got.info["auc"] - 0.5) < 0.06 and len(got.info["auc_folds"]) == SMALL["folds"]


def test_null_inside_select(x, y, null, planted):
    inside = trees.select(x, y, seed=0, n_jobs=2, folds=3, repeats=2, null_shuffles=2)
    for key in ("max", "auc", "n_split"):
        assert inside.info["null"][key] == null[key][:2]
    assert inside.info["threshold"] == max(null["max"][:2])
    assert np.array_equal(inside.score, planted.score) and inside.info["auc_folds"] == planted.info["auc_folds"]
    assert np.array_equal(inside.info["importance_sd"], planted.info["importance_sd"])


def test_skip_unused_features(x, y):
    train, test = np.arange(N) < 800, np.arange(N) >= 800
    with threadpool_limits(1, user_api="openmp"):
        model = HistGradientBoostingClassifier(max_iter=3, max_leaf_nodes=3, random_state=0).fit(x[train], y[train])
        used = trees.split_features(model)
        assert 0 < len(used) < P
        shortcut, whole = trees.held_out_importance(model, x[test], y[test], repeats=3, seed=5)
        plain, _ = trees.held_out_importance(model, x[test], y[test], repeats=3, seed=5, features=range(P))
        twice, _ = trees.held_out_importance(model, x[test], y[test], repeats=3, seed=5, features=[PLANTED, PLANTED])
        assert whole == trees.auc(model.decision_function(x[test]), y[test])
    assert np.array_equal(shortcut, plain) and twice[PLANTED] == plain[PLANTED]
    assert (plain[np.setdiff1d(np.arange(P), used)] == 0).all() and plain[PLANTED] > 0
