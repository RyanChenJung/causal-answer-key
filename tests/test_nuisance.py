"""The nuisance helpers shared by every ML estimator (spec §6.6, ticket C2)."""
import numpy as np
import pytest
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import clone, is_classifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from answerkey.toolkit import FROZEN, ClippedClassifier, make_splitter, shared_propensity


@pytest.fixture(scope="module")
def data():
    """A small binary-treatment problem whose true propensity reaches far beyond [0.01, 0.99]."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2_000, 3))
    T = (rng.random(2_000) < 1 / (1 + np.exp(-6 * X[:, 0]))).astype(int)
    Y = 0.5 * T + X[:, 1] + rng.normal(size=2_000)
    return X, T, Y


def test_make_splitter_is_the_seeded_stratified_5_fold_object():
    cv = make_splitter(123)
    assert isinstance(cv, StratifiedKFold)
    assert (cv.n_splits, cv.shuffle, cv.random_state) == (5, True, 123)


def test_clipped_classifier_survives_clone_and_is_a_classifier():
    model = ClippedClassifier(LGBMClassifier(**FROZEN, random_state=7), lo=0.02, hi=0.97)
    copy = clone(model)
    assert is_classifier(model) and is_classifier(copy)
    assert copy is not model and copy.base is not model.base
    assert copy.get_params()["lo"] == 0.02 and copy.get_params()["hi"] == 0.97
    assert copy.base.get_params() == model.base.get_params()


def test_clipped_classifier_clips_column_1_and_mirrors_column_0(data):
    X, T, _ = data
    raw = LogisticRegression(C=np.inf, max_iter=2000).fit(X, T).predict_proba(X)[:, 1]
    assert raw.min() < 0.01 and raw.max() > 0.99  # the test needs probabilities to clip

    model = ClippedClassifier(LogisticRegression(C=np.inf, max_iter=2000)).fit(X, T)
    proba = model.predict_proba(X)
    np.testing.assert_array_equal(model.classes_, [0, 1])
    np.testing.assert_allclose(proba[:, 1], np.clip(raw, 0.01, 0.99))
    np.testing.assert_allclose(proba[:, 0], 1 - proba[:, 1])
    np.testing.assert_array_equal(model.predict(X), (proba[:, 1] > 0.5).astype(int))
    assert not hasattr(model.base, "classes_")  # fit works on a clone, never on the constructor argument

    narrow = ClippedClassifier(LogisticRegression(C=np.inf, max_iter=2000), lo=0.1, hi=0.8).fit(X, T)
    np.testing.assert_allclose(narrow.predict_proba(X)[:, 1], np.clip(raw, 0.1, 0.8))


def test_clipped_classifier_works_as_econml_model_t(data):
    from econml.dml import LinearDML

    X, T, Y = data
    est = LinearDML(model_y=LGBMRegressor(**FROZEN, random_state=1),
                    model_t=ClippedClassifier(LGBMClassifier(**FROZEN, random_state=1)),
                    discrete_treatment=True, cv=make_splitter(1), random_state=1)
    est.fit(Y, T, X=X)
    assert np.isfinite(est.ate(X))


def test_shared_propensity_matches_the_spec_formula_and_is_deterministic(data):
    X, T, _ = data
    e_hat = shared_propensity(X, T, draw_seed=5)
    expected = np.clip(cross_val_predict(LGBMClassifier(**FROZEN, random_state=5), X, T,
                                         cv=StratifiedKFold(5, shuffle=True, random_state=5),
                                         method="predict_proba")[:, 1], 0.01, 0.99)
    assert e_hat.shape == (len(T),)
    np.testing.assert_array_equal(e_hat, expected)
    np.testing.assert_array_equal(e_hat, shared_propensity(X, T, draw_seed=5))
    assert e_hat.min() >= 0.01 and e_hat.max() <= 0.99
    assert not np.array_equal(e_hat, shared_propensity(X, T, draw_seed=6))
