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
    """The top decile of one feature raises P(y) from 0.5 to 0.9; below it the feature says nothing."""
    top = x[:, PLANTED] >= np.quantile(x[:, PLANTED], 0.9)
    return np.random.default_rng(1).random(N) < np.where(top, 0.9, 0.5)


@pytest.fixture(scope="module")
def null(x, y):
    """One threshold for the feature matrix and class sizes, shared by every label on it, as in the analysis."""
    return trees.null_threshold(x, int(y.sum()), seed=0, shuffles=6, **SMALL)


@pytest.fixture(scope="module")
def planted(x, y, null):
    return trees.select(x, y, seed=0, null=null, **SMALL)


def test_auc_counts_ties_as_half():
    rng = np.random.default_rng(2)
    labels, score = rng.random(200) < 0.4, rng.integers(0, 5, 200).astype(float)
    assert trees.auc(labels, score) == pytest.approx(roc_auc_score(labels, score), abs=1e-12)


def test_planted_threshold_effect_is_selected(planted, null):
    assert planted.selected.tolist() == [j == PLANTED for j in range(P)]
    assert planted.score.argmax() == PLANTED and planted.score[PLANTED] > 2 * null["threshold"]
    assert planted.info["auc"] > 0.55 and planted.info["split_folds"][PLANTED] == SMALL["folds"]
    assert planted.info["threshold"] == null["threshold"] == max(null["max"])


def test_nothing_is_selected_with_shuffled_labels(x, y, null):
    # By construction a shuffle is selected with probability 1 / (shuffles + 1), so this is one fixed draw.
    got = trees.select(x, np.random.default_rng(3).permutation(y), seed=0, null=null, **SMALL)
    assert not got.selected.any()
    assert abs(got.info["auc"] - 0.5) < 0.06 and len(got.info["auc_folds"]) == SMALL["folds"]


def test_null_computed_inside_select_is_the_same_and_n_jobs_changes_nothing(x, y, null, planted):
    inside = trees.select(x, y, seed=0, n_jobs=2, folds=3, repeats=2, null_shuffles=2)
    for key in ("max", "auc", "n_split"):  # a shorter null is the first shuffles of a longer one
        assert inside.info["null"][key] == null[key][:2]
    assert inside.info["threshold"] == max(null["max"][:2])
    assert np.array_equal(inside.score, planted.score) and inside.info["auc_folds"] == planted.info["auc_folds"]
    assert np.array_equal(inside.info["importance_sd"], planted.info["importance_sd"])


def test_null_from_another_sample_size_or_setting_is_refused(x, y, null):
    with pytest.raises(ValueError, match="rows"):
        trees.select(x[: N // 2], y[: N // 2], null=null, **SMALL)
    with pytest.raises(ValueError, match="settings"):
        trees.select(x, y, null=null, n_jobs=1, folds=4, repeats=2)


def test_labels_that_are_not_two_usable_classes_are_refused(x, y, null, planted):
    assert np.array_equal(trees.select(x, y.astype(int), seed=0, null=null, **SMALL).score, planted.score)
    with pytest.raises(ValueError, match="bool"):  # the coding of components.label: as "not zero" it is one class
        trees.select(x, np.where(y, 1, -1), null=null, **SMALL)
    with pytest.raises(ValueError, match="one per row"):  # the folds come from y: x would be read at its first rows
        trees.select(x, y[: N - 100], null=null, **SMALL)
    with pytest.raises(ValueError, match="each class"):  # fewer True rows than folds: a fold's AUC is undefined
        trees.select(x, np.arange(N) < 2, null=null, **SMALL)
    with pytest.raises(ValueError, match="each class"):
        trees.null_threshold(x, N, shuffles=1, **SMALL)


def test_skipping_unused_features_gives_the_plain_importances(x, y):
    train, test = np.arange(N) < 800, np.arange(N) >= 800
    with threadpool_limits(1, user_api="openmp"):  # as inside select; many threads on tiny inputs only wait
        model = HistGradientBoostingClassifier(max_iter=3, max_leaf_nodes=3, random_state=0).fit(x[train], y[train])
        used = trees.split_features(model)
        assert 0 < len(used) < P  # some features are skipped
        shortcut, whole = trees.held_out_importance(model, x[test], y[test], repeats=3, seed=5)
        plain, _ = trees.held_out_importance(model, x[test], y[test], repeats=3, seed=5, features=range(P))
        twice, _ = trees.held_out_importance(model, x[test], y[test], repeats=3, seed=5, features=[PLANTED, PLANTED])
        assert whole == trees.auc(y[test], model.decision_function(x[test]))
    assert np.array_equal(shortcut, plain) and twice[PLANTED] == plain[PLANTED]
    assert (plain[np.setdiff1d(np.arange(P), used)] == 0).all() and plain[PLANTED] > 0
