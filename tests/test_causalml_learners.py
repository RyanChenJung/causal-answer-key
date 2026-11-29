"""CausalML X and R learners E11 and E12 (spec §6.5 to §6.7, §6.12, Appendix B; ticket C5)."""
import causalml.inference.meta.base as causalml_base
import causalml.inference.meta.rlearner as causalml_rlearner
import numpy as np
import pytest
from causalml.inference.meta import BaseRRegressor, BaseXRegressor
from lightgbm import LGBMRegressor
from sklearn.model_selection import KFold

from answerkey import toolkit
from answerkey.toolkit import (ADJUSTMENT_SETS, CANDIDATES, CPROXY_ESTIMATORS, ESTIMATORS, load_data, load_draw,
                               shared_propensity)


def spec_lgbm(seed):
    """The §6.6 frozen LightGBM settings, transcribed from the spec rather than read from FROZEN."""
    return LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=1.0,
                         colsample_bytree=1.0, verbose=-1, n_jobs=1, random_state=seed)


@pytest.fixture(scope="module")
def df():
    return load_data(verbose=False)


@pytest.fixture(scope="module", params=["A", "C"])
def draw(df, request):
    data, _, seed = load_draw(df, request.param, 0)
    adj = ADJUSTMENT_SETS[request.param]
    X, T = data[adj].to_numpy(dtype=float), data.treatment.to_numpy()
    return data, adj, seed, X, T, data.gave.to_numpy(dtype=float), shared_propensity(X, T, seed)


def test_e11_and_e12_are_registered_exploration_rows():
    assert {"E11", "E12"} <= set(ESTIMATORS)
    assert not {"E11", "E12"} & (set(CANDIDATES) | set(CPROXY_ESTIMATORS))


def test_learners_match_a_literal_transcription_of_appendix_b(draw):
    data, adj, seed, X, T, Y, e_hat = draw
    x_ate = BaseXRegressor(learner=spec_lgbm(seed)).estimate_ate(X, T, Y, p=e_hat)[0]
    r = BaseRRegressor(learner=spec_lgbm(seed), n_fold=5, random_state=seed)
    r.cv_n_jobs = 1
    r_ate = r.estimate_ate(X, T, Y, p=e_hat)[0]
    for est_id, ate in (("E11", x_ate), ("E12", r_ate)):
        row = ESTIMATORS[est_id](data, adj, seed, p_true=np.full(len(data), 0.5), e_hat=e_hat)
        assert row["estimate_pp"] == 100 * ate.item(), est_id
        assert np.isnan([row["ci_lo_pp"], row["ci_hi_pp"], row["se_pp"]]).all(), est_id


def test_the_shared_propensity_is_what_reaches_causalml(draw, monkeypatch):
    """e_hat=None means the shared propensity, never CausalML's own ElasticNet fallback; a different e_hat
    changes both estimates, so p= is really used."""
    data, adj, seed, X, T, Y, e_hat = draw

    def no_fallback(*args, **kwargs):
        raise AssertionError("CausalML fitted its own propensity model")

    monkeypatch.setattr(causalml_base.BaseLearner, "_set_propensity_models", no_fallback)
    for est_id in ("E11", "E12"):
        given = ESTIMATORS[est_id](data, adj, seed, e_hat=e_hat)["estimate_pp"]
        decoy = np.full(len(data), 0.5)  # p_true must never stand in for the missing e_hat
        assert ESTIMATORS[est_id](data, adj, seed, p_true=decoy)["estimate_pp"] == given, est_id
        shifted = ESTIMATORS[est_id](data, adj, seed, e_hat=np.clip(e_hat + 0.01, 0.01, 0.99))["estimate_pp"]
        assert shifted != given, est_id


def test_e12_cross_fits_single_threaded_on_its_own_seeded_kfold(draw, monkeypatch):
    """§6.6 known deviation (unstratified KFold from n_fold and random_state) and §6.12 cv_n_jobs = 1."""
    data, adj, seed, *_ = draw
    calls = []
    original = causalml_rlearner.cross_val_predict

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(causalml_rlearner, "cross_val_predict", spy)
    ESTIMATORS["E12"](data, adj, seed)
    assert len(calls) == 1
    cv = calls[0]["cv"]
    assert type(cv) is KFold and (cv.n_splits, cv.shuffle, cv.random_state) == (5, True, seed)
    assert calls[0]["n_jobs"] == 1


def test_every_lightgbm_gets_the_frozen_settings_and_the_draw_seed(draw, monkeypatch):
    """Pins n_jobs=1 (spec §6.12) and random_state, which do not change these estimates and so are
    invisible to the literal-transcription test."""
    data, adj, seed, *_, e_hat = draw
    for est_id in ("E11", "E12"):
        made = []
        monkeypatch.setattr(toolkit, "LGBMRegressor", lambda **kw: made.append(kw) or LGBMRegressor(**kw))
        ESTIMATORS[est_id](data, adj, seed, e_hat=e_hat)
        assert made, est_id
        assert all(LGBMRegressor(**kw).get_params() == spec_lgbm(seed).get_params() for kw in made), est_id
