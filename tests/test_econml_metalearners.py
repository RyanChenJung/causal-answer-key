"""EconML meta-learners E5, E5d, E6 and E7 (spec §6.5, §6.6; ticket C4a).

Each registered estimator must give exactly the estimate of a learner built here from the spec's text, so a
changed learner, LightGBM setting or adjustment set shows up as a different number. The draws are B and C:
in C the adjustment set is not FEATURES, so a learner that built X from FEATURES would fail. A missing seed
or an unclipped propensity does not move the number on these draws (subsample = colsample_bytree = 1.0
leaves LightGBM nothing to draw at random), so the constructor-argument tests below catch those."""
import numpy as np
import pytest
from econml.metalearners import SLearner, TLearner, XLearner
from lightgbm import LGBMClassifier, LGBMRegressor

from answerkey import toolkit
from answerkey.toolkit import ADJUSTMENT_SETS, CANDIDATES, ESTIMATORS, ClippedClassifier, load_data, load_draw

METALEARNERS = ("E5", "E5d", "E6", "E7")


def spec_lgbm(cls, seed):
    """The §6.6 frozen LightGBM settings, transcribed from the spec rather than read from FROZEN."""
    return cls(n_estimators=150, learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=1.0,
               colsample_bytree=1.0, verbose=-1, n_jobs=1, random_state=seed)


def spec_learner(est_id, seed):
    reg = spec_lgbm(LGBMRegressor, seed)
    if est_id == "E5":
        return SLearner(overall_model=reg)
    if est_id == "E5d":
        return SLearner(overall_model=LGBMRegressor(n_jobs=1, verbose=-1, random_state=seed))
    if est_id == "E6":
        return TLearner(models=reg)
    return XLearner(models=reg, cate_models=spec_lgbm(LGBMRegressor, seed),
                    propensity_model=ClippedClassifier(spec_lgbm(LGBMClassifier, seed), lo=0.01, hi=0.99))


@pytest.fixture(scope="module")
def df():
    return load_data(verbose=False)


@pytest.fixture(scope="module", params=["B", "C"])
def draw(df, request):
    data, _, seed = load_draw(df, request.param, 0)
    adj = ADJUSTMENT_SETS[request.param]
    return data, adj, seed, data[adj].to_numpy(dtype=float), data.treatment.to_numpy(), data.gave.to_numpy(dtype=float)


def test_metalearners_are_registered_exploration_rows():
    assert set(METALEARNERS) <= set(ESTIMATORS)
    assert not set(METALEARNERS) & set(CANDIDATES)


@pytest.mark.parametrize("est_id", METALEARNERS)
def test_metalearner_matches_the_spec_settings(draw, est_id):
    data, adj, seed, X, T, Y = draw
    row = ESTIMATORS[est_id](data, adj, seed)
    expected = 100 * spec_learner(est_id, seed).fit(Y, T, X=X).ate(X)
    assert row["estimate_pp"] == pytest.approx(expected, rel=0, abs=1e-12)
    assert np.isnan([row["ci_lo_pp"], row["ci_hi_pp"], row["se_pp"]]).all()


def test_e5d_is_not_the_frozen_s_learner(draw):
    data, adj, seed, *_ = draw
    assert ESTIMATORS["E5d"](data, adj, seed)["estimate_pp"] != ESTIMATORS["E5"](data, adj, seed)["estimate_pp"]


def _spy(monkeypatch, name):
    """Replace toolkit.<name> by a subclass that records its constructor arguments."""
    seen = {}
    base = getattr(toolkit, name)

    class Spy(base):
        def __init__(self, **kwargs):
            seen.update(kwargs)
            super().__init__(**kwargs)

    monkeypatch.setattr(toolkit, name, Spy)
    return seen


@pytest.mark.parametrize("est_id, cls, models", [("E5", "SLearner", ["overall_model"]),
                                                 ("E5d", "SLearner", ["overall_model"]),
                                                 ("E6", "TLearner", ["models"]),
                                                 ("E7", "XLearner", ["models", "cate_models"])])
def test_every_outcome_model_has_the_spec_settings_and_the_draw_seed(draw, monkeypatch, est_id, cls, models):
    """The seed check cannot rest on the estimate alone: with subsample = colsample_bytree = 1.0, LightGBM
    draws nothing at random, so an unseeded model gives the same number (a planted fault showed this).
    The whole parameter dict is compared, so a dropped n_jobs=1 or verbose=-1 fails too."""
    seen = _spy(monkeypatch, cls)
    data, adj, seed, *_ = draw
    ESTIMATORS[est_id](data, adj, seed)
    expected = spec_learner(est_id, seed)
    for name in models:
        assert isinstance(seen[name], LGBMRegressor), f"{name} must be a regressor (spec §6.6)"
        assert seen[name].get_params() == getattr(expected, name).get_params(), f"{name} settings differ"


def test_e7_fits_a_clipped_propensity(draw, monkeypatch):
    """E7's propensity must be the clipped frozen classifier; EconML clones it and fits it in-sample."""
    seen = _spy(monkeypatch, "XLearner")
    data, adj, seed, *_ = draw
    ESTIMATORS["E7"](data, adj, seed)
    model = seen["propensity_model"]
    assert isinstance(model, ClippedClassifier) and (model.lo, model.hi) == (0.01, 0.99)
    assert isinstance(model.base, LGBMClassifier)
    assert model.base.get_params() == spec_lgbm(LGBMClassifier, seed).get_params()
