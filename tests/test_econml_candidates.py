"""EconML candidates E8 to E10 and the DoWhy route (spec §6.5 to §6.7, Appendix B; ticket C4b)."""
import nbformat
import numpy as np
import pytest
from econml.dml import CausalForestDML, LinearDML
from econml.dr import LinearDRLearner
from lightgbm import LGBMClassifier, LGBMRegressor
from nbclient import NotebookClient
from sklearn.model_selection import StratifiedKFold

from answerkey import toolkit
from answerkey.toolkit import (ADJUSTMENT_SETS, CANDIDATES, CPROXY_ESTIMATORS, ESTIMATORS, ClippedClassifier,
                               econml_params, econml_route, fit_e9, load_data, load_draw, shared_propensity)


def spec_lgbm(cls, seed):
    """The §6.6 frozen LightGBM settings, transcribed from the spec rather than read from FROZEN."""
    return cls(n_estimators=150, learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=1.0,
               colsample_bytree=1.0, verbose=-1, n_jobs=1, random_state=seed)


def spec_splitter(seed):
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)


@pytest.fixture(scope="module")
def df():
    return load_data(verbose=False)


@pytest.fixture(scope="module", params=["A", "C"])
def draw(df, request):
    """Draw 0 of A and of C: the two draws the §7 refuters run on."""
    data, _, seed = load_draw(df, request.param, 0)
    adj = ADJUSTMENT_SETS[request.param]
    X = data[adj].to_numpy(dtype=float)
    return data, adj, seed, X, data.treatment.to_numpy(), data.gave.to_numpy(dtype=float)


def test_e8_to_e10_are_registered_candidates():
    assert {"E8", "E9", "E10"} <= set(ESTIMATORS) & set(CANDIDATES) & set(CPROXY_ESTIMATORS)


def test_candidates_match_a_literal_transcription_of_the_spec(draw):
    """Each registered function equals the §6.6 and §6.7 calls written out by hand, to the last bit."""
    data, adj, seed, X, T, Y = draw
    dr = LinearDRLearner(model_propensity=spec_lgbm(LGBMClassifier, seed), model_regression=spec_lgbm(LGBMRegressor, seed),
                         min_propensity=0.01, cv=spec_splitter(seed), mc_iters=1, random_state=seed).fit(Y, T, X=X)
    dml = LinearDML(model_y=spec_lgbm(LGBMRegressor, seed),
                    model_t=ClippedClassifier(spec_lgbm(LGBMClassifier, seed), lo=0.01, hi=0.99),
                    discrete_treatment=True, cv=spec_splitter(seed), mc_iters=1, random_state=seed).fit(Y, T, X=X)
    forest = CausalForestDML(model_y=spec_lgbm(LGBMRegressor, seed),
                             model_t=ClippedClassifier(spec_lgbm(LGBMClassifier, seed), lo=0.01, hi=0.99),
                             discrete_treatment=True, n_estimators=500, min_samples_leaf=50, max_samples=0.45,
                             honest=True, cv=spec_splitter(seed), mc_iters=1, n_jobs=1,
                             random_state=seed).fit(Y, T, X=X).ate__inference()
    expected = {
        "E8": (dr.ate(X, T0=0, T1=1), *dr.ate_interval(X, T0=0, T1=1, alpha=0.05)),
        "E9": (dml.ate(X), *dml.ate_interval(X, alpha=0.05)),
        "E10": (forest.point_estimate.item(), *(b.item() for b in forest.conf_int(alpha=0.05))),
    }
    e_hat = shared_propensity(X, T, seed)
    for est_id, (ate, lo, hi) in expected.items():
        row = ESTIMATORS[est_id](data, adj, seed, p_true=np.full(len(data), 0.5), e_hat=e_hat)
        assert (row["estimate_pp"], row["ci_lo_pp"], row["ci_hi_pp"]) == (100 * ate, 100 * lo, 100 * hi), est_id
        assert row["ci_lo_pp"] < row["estimate_pp"] < row["ci_hi_pp"], est_id
        assert row["se_pp"] == pytest.approx((row["ci_hi_pp"] - row["ci_lo_pp"]) / (2 * 1.959964), rel=1e-12)


def test_econml_params_follow_section_6_6():
    seed = 123
    for est_id in ("E8", "E9", "E10"):
        params = econml_params(est_id, seed)
        cv = params["cv"]
        assert isinstance(cv, StratifiedKFold) and (cv.n_splits, cv.shuffle, cv.random_state) == (5, True, seed)
        assert params["mc_iters"] == 1 and params["random_state"] == seed
        models = [params[k] for k in ("model_propensity", "model_regression", "model_y", "model_t") if k in params]
        for m in models:
            base = m.base if isinstance(m, ClippedClassifier) else m
            assert base.get_params() == spec_lgbm(type(base), seed).get_params(), est_id
    assert econml_params("E8", seed)["min_propensity"] == 0.01
    assert isinstance(econml_params("E8", seed)["model_propensity"], LGBMClassifier)
    for est_id in ("E9", "E10"):
        t = econml_params(est_id, seed)["model_t"]
        assert isinstance(t, ClippedClassifier) and (t.lo, t.hi) == (0.01, 0.99)
        assert econml_params(est_id, seed)["discrete_treatment"] is True
    forest = econml_params("E10", seed)
    assert {k: forest[k] for k in ("n_estimators", "min_samples_leaf", "max_samples", "honest", "n_jobs")} == dict(
        n_estimators=500, min_samples_leaf=50, max_samples=0.45, honest=True, n_jobs=1)
    assert econml_params("E8", seed)["cv"] is not econml_params("E8", seed)["cv"]  # fresh objects
    with pytest.raises(ValueError):
        econml_params("E7", seed)


def test_e9_cross_fits_on_the_same_folds_as_the_shared_propensity(draw):
    """§6.6: one seeded splitter gives EconML and the shared propensity identical folds, so E9's
    treatment residual is exactly T - e_hat."""
    data, adj, seed, X, T, Y = draw
    est = LinearDML(**econml_params("E9", seed)).fit(Y, T, X=X, cache_values=True)
    t_res = est.residuals_[1].ravel()
    np.testing.assert_allclose(t_res, T - shared_propensity(X, T, seed), rtol=0, atol=1e-12)
    assert fit_e9(data, adj, seed).ate(X) == est.ate(X)


def test_fit_e9_supports_the_section_7_sensitivity_calls(draw):
    data, adj, seed, X, T, Y = draw
    est = fit_e9(data, adj, seed)
    assert isinstance(est, LinearDML)
    assert est.robustness_value(alpha=0.05) >= 0
    lo, hi = est.sensitivity_interval(alpha=0.05, c_y=0, c_t=0, interval_type="theta")
    assert lo == hi


@pytest.mark.parametrize("est_id", ["E8", "E9"])
def test_econml_route_reproduces_the_direct_fit(draw, est_id):
    data, adj, seed, X, T, Y = draw
    model, estimand, estimate = econml_route(est_id, data, adj, seed)
    direct_pp = ESTIMATORS[est_id](data, adj, seed)["estimate_pp"]
    assert abs(100 * estimate.value - direct_pp) < 1e-7  # the 1e-9 check, on the pp scale
    assert sorted(estimand.get_backdoor_variables()) == sorted(adj)
    assert estimate.estimator._effect_modifier_names == list(adj)
    fitted = estimate.estimator.estimator
    assert type(fitted).__name__ == {"E8": "LinearDRLearner", "E9": "LinearDML"}[est_id]
    assert (fitted.cv.n_splits, fitted.cv.random_state) == (5, seed)


def test_econml_route_covers_only_e8_and_e9(df):
    data, _, seed = load_draw(df, "A", 0)
    for est_id in ("E10", "E1"):
        with pytest.raises(ValueError):
            econml_route(est_id, data, ADJUSTMENT_SETS["A"], seed)


def test_econml_route_raises_when_the_route_and_the_direct_fit_disagree(df, monkeypatch):
    """The §6.5 assertion must fire: shift only the direct fit's ate(X) by 2e-9 (DoWhy averages effect(X))."""
    data, _, seed = load_draw(df, "A", 0)
    ate = LinearDML.ate
    monkeypatch.setattr(LinearDML, "ate", lambda self, X=None, **kw: ate(self, X, **kw) + 2e-9)
    with pytest.raises(AssertionError, match="DoWhy route"):
        econml_route("E9", data, ADJUSTMENT_SETS["A"], seed)


def test_c4b_names_are_exported_for_the_star_import():
    assert {"FOREST", "ECONML_CLASSES", "econml_params", "fit_e9", "econml_route"} <= set(toolkit.__all__)


def test_toolkit_import_writes_nothing_to_stderr_in_a_kernel():
    """Spec §12.4: DoWhy, EconML and CausalML load tqdm.auto, which warns in Jupyter without ipywidgets."""
    nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(
        "import warnings\n"
        'warnings.filterwarnings("ignore", category=SyntaxWarning)\n'
        'warnings.filterwarnings("ignore", category=FutureWarning)\n'
        "from answerkey.toolkit import *")])
    NotebookClient(nb, timeout=300, kernel_name="python3").execute()
    stderr = [o.get("text", "") for o in nb.cells[0].outputs if o.get("name") == "stderr"]
    assert not stderr, stderr
