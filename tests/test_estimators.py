"""Shared estimator contract (spec §6.5, §12.8): every registered estimator returns the ci_row keys on a
dev draw. Estimators that are not registered yet are skipped."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from answerkey.toolkit import (ADJUSTMENT_SETS, CANDIDATES, ESTIMATOR_IDS, ESTIMATORS, FEATURES, TIE_BAND_PP,
                               TRUTH_PP, complete_cases, difference_in_means_pp, e2_dropped_strata, fit_e1,
                               load_data, load_draw, shared_propensity, with_features)


@pytest.fixture(scope="module")
def dev_draw():
    data, p_true, seed = load_draw(load_data(verbose=False), "A", 0)
    adj = ADJUSTMENT_SETS["A"]
    e_hat = shared_propensity(data[adj].to_numpy(dtype=float), data.treatment.to_numpy(), seed)
    return data, adj, seed, p_true, e_hat


@pytest.mark.parametrize("est_id", ESTIMATOR_IDS)
def test_registered_estimator_returns_a_ci_row_on_a_dev_draw(dev_draw, est_id):
    if est_id not in ESTIMATORS:
        pytest.skip(f"{est_id} is not registered yet")
    data, adj, seed, p_true, e_hat = dev_draw
    row = ESTIMATORS[est_id](data, adj, seed, p_true=p_true, e_hat=e_hat)
    assert sorted(row) == ["ci_hi_pp", "ci_lo_pp", "estimate_pp", "se_pp"]
    assert all(type(v) is float for v in row.values())
    assert np.isfinite(row["estimate_pp"])
    if est_id in CANDIDATES:
        assert row["ci_lo_pp"] <= row["estimate_pp"] <= row["ci_hi_pp"]
        assert row["se_pp"] == pytest.approx((row["ci_hi_pp"] - row["ci_lo_pp"]) / (2 * 1.959964), rel=1e-12)
    else:
        assert np.isnan([row["ci_lo_pp"], row["ci_hi_pp"], row["se_pp"]]).all()


# --- [C3] DoWhy estimators and reference rows (spec §6.5 to §6.7, Appendix B) -------------------------

C3_IDS = ("R0", "R1", "R2", "E1", "E2", "E3", "E4")


@pytest.fixture(scope="module")
def rct():
    return with_features(complete_cases(load_data(verbose=False)))


@pytest.mark.parametrize("est_id", C3_IDS)
def test_c3_estimators_are_registered(est_id):
    assert est_id in ESTIMATORS


@pytest.mark.parametrize("est_id", C3_IDS)
def test_c3_estimators_are_within_the_tie_band_on_the_rct(rct, est_id):
    row = ESTIMATORS[est_id](rct, FEATURES, 20261208)
    assert abs(row["estimate_pp"] - TRUTH_PP) < TIE_BAND_PP


def test_r0_is_the_naive_difference_in_means(dev_draw):
    data, adj, seed, p_true, e_hat = dev_draw
    row = ESTIMATORS["R0"](data, adj, seed)
    assert row["estimate_pp"] == pytest.approx(difference_in_means_pp(data.gave, data.treatment)[0], abs=1e-12)


def test_r1_is_hajek_ipw_with_the_true_p(dev_draw):
    data, adj, seed, p_true, e_hat = dev_draw
    T, Y, p = data.treatment.to_numpy(float), data.gave.to_numpy(float), np.asarray(p_true)
    expected = 100 * (np.sum(T * Y / p) / np.sum(T / p) - np.sum((1 - T) * Y / (1 - p)) / np.sum((1 - T) / (1 - p)))
    assert ESTIMATORS["R1"](data, adj, seed, p_true=p_true)["estimate_pp"] == pytest.approx(expected, abs=1e-12)


def test_r1_without_p_true_reduces_to_r0(rct):
    r1 = ESTIMATORS["R1"](rct, FEATURES, 20261208)["estimate_pp"]
    assert r1 == pytest.approx(ESTIMATORS["R0"](rct, FEATURES, 20261208)["estimate_pp"], abs=1e-9)


@pytest.mark.parametrize("scenario", ["A", "C"])
def test_e1_point_is_dowhy_and_ci_is_hc2_on_the_same_design(scenario):
    """A's adjustment set is all of FEATURES, so only C can tell `adj` from FEATURES in the design."""
    data, _, seed = load_draw(load_data(verbose=False), scenario, 0)
    adj = ADJUSTMENT_SETS[scenario]
    row = ESTIMATORS["E1"](data, adj, seed)
    design = sm.add_constant(data[["treatment", *adj]].astype(float), has_constant="add")
    ols = sm.OLS(data.gave.astype(float), design).fit(cov_type="HC2")
    lo, hi = ols.conf_int(alpha=0.05).loc["treatment"]
    assert row["estimate_pp"] == pytest.approx(100 * ols.params["treatment"], abs=1e-9)
    assert (row["ci_lo_pp"], row["ci_hi_pp"]) == pytest.approx((100 * lo, 100 * hi), abs=1e-9)
    default_ci = np.asarray(fit_e1(data, adj)[2].get_confidence_intervals()).ravel() * 100
    assert not np.allclose(default_ci, [row["ci_lo_pp"], row["ci_hi_pp"]], atol=1e-6)  # HC2 differs from default


def test_fit_e1_returns_model_estimand_estimate_and_uses_the_adjustment_set_without_a_graph(dev_draw):
    data, adj, seed, p_true, e_hat = dev_draw
    model, estimand, estimate = fit_e1(data, adj)
    assert set(estimand.backdoor_variables["backdoor"]) == set(adj)
    assert estimate.value * 100 == pytest.approx(ESTIMATORS["E1"](data, adj, seed)["estimate_pp"], abs=1e-9)


def test_scenario_c_adjustment_set_is_passed_through_unchanged():
    data, _, _ = load_draw(load_data(verbose=False), "C", 0)
    adj = ADJUSTMENT_SETS["C"]
    assert set(fit_e1(data, adj)[1].backdoor_variables["backdoor"]) == set(adj)


@pytest.mark.parametrize("scenario", ["A", "C"])
def test_dowhy_backdoor_set_keeps_the_order_of_adj(scenario):
    """Without a graph DoWhy builds the backdoor set from a Python set, so its order follows the hash seed."""
    data, _, _ = load_draw(load_data(verbose=False), scenario, 0)
    adj = ADJUSTMENT_SETS[scenario]
    estimand = fit_e1(data, adj)[1]
    assert all(cols == list(adj) for cols in estimand.backdoor_variables.values())


HASH_SEED_PROBE = """
from answerkey.toolkit import ADJUSTMENT_SETS, ESTIMATORS, load_data, load_draw
df = load_data(verbose=False)
for scenario, est_id in [("C", "E3"), ("A", "R2")]:
    data, _, seed = load_draw(df, scenario, 0)
    print(est_id, scenario, repr(ESTIMATORS[est_id](data, ADJUSTMENT_SETS[scenario], seed)["estimate_pp"]))
"""


def test_e3_and_r2_do_not_depend_on_the_hash_seed():
    """Each loky worker and notebook kernel has its own hash seed, and the export recheck (§12.5) compares
    a fresh run with the cache at atol=1e-9. Without the fixed backdoor order, E3 on C draw 0 is 1.264 pp
    under PYTHONHASHSEED=0 and 1.332 pp under 1, and R2 on A draw 0 moves in the sixth decimal."""
    outputs = []
    for hash_seed in ("0", "1"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        run = subprocess.run([sys.executable, "-c", HASH_SEED_PROBE], env=env, capture_output=True, text=True,
                             check=True)
        outputs.append(run.stdout)
    assert outputs[0] == outputs[1], outputs


DOWHY_CALLS = {
    "R2": ("backdoor.propensity_score_weighting", None),
    "E1": ("backdoor.linear_regression", None),
    "E2": ("backdoor.propensity_score_stratification", dict(num_strata=5, clipping_threshold=1)),
    "E3": ("backdoor.propensity_score_matching", dict()),
    "E4": ("backdoor.propensity_score_weighting",
           dict(weighting_scheme="ips_normalized_weight", min_ps_score=0.01, max_ps_score=0.99)),
}


@pytest.mark.parametrize("est_id", DOWHY_CALLS)
def test_dowhy_estimators_pass_the_frozen_settings(monkeypatch, dev_draw, est_id):
    """Spec §6.5 to §6.7: the RCT tie band cannot see these settings, because there the propensity is
    almost constant. So spy on the one call each estimator makes to DoWhy."""
    from dowhy import CausalModel

    calls = []
    original = CausalModel.estimate_effect

    def spy(self, estimand, **kwargs):
        calls.append(kwargs)
        return original(self, estimand, **kwargs)

    monkeypatch.setattr(CausalModel, "estimate_effect", spy)
    data, adj, seed, p_true, e_hat = dev_draw
    ESTIMATORS[est_id](data, adj, seed)
    assert len(calls) == 1
    call = calls[0]
    method_name, params = DOWHY_CALLS[est_id]
    assert call["method_name"] == method_name
    assert call["target_units"] == "ate"
    assert call["effect_modifiers"] == []
    if params is None:
        assert call["method_params"] is None
        return
    got = dict(call["method_params"])
    ps_model = got.pop("propensity_score_model")
    assert got == params
    assert isinstance(ps_model, Pipeline) and len(ps_model.steps) == 2
    scaler, logit = (step for _, step in ps_model.steps)
    assert type(scaler) is StandardScaler and scaler.get_params() == StandardScaler().get_params()
    assert type(logit) is LogisticRegression
    assert logit.get_params() == LogisticRegression(C=np.inf, max_iter=2000).get_params()


def test_dowhy_methods_do_not_share_propensity_scores_or_touch_the_callers_data(dev_draw):
    """DoWhy caches a `propensity_score` column; a shared model would let R2's clipped scores leak into E4."""
    data, adj, seed, p_true, e_hat = dev_draw
    before = data.copy()
    alone = ESTIMATORS["E4"](data, adj, seed)["estimate_pp"]
    ESTIMATORS["R2"](data, adj, seed)
    after_r2 = ESTIMATORS["E4"](data, adj, seed)["estimate_pp"]
    assert alone == pytest.approx(after_r2, abs=1e-12)
    assert alone != pytest.approx(ESTIMATORS["R2"](data, adj, seed)["estimate_pp"], abs=1e-6)
    pd.testing.assert_frame_equal(data, before)


def test_e2_dropped_strata_matches_dowhys_own_propensity_column(dev_draw):
    from answerkey.toolkit import _dowhy_fit, _ps_model

    data, adj, seed, p_true, e_hat = dev_draw
    params = dict(propensity_score_model=_ps_model(), num_strata=5, clipping_threshold=1)
    model = _dowhy_fit(data, adj, "backdoor.propensity_score_stratification", params)[0]
    ps = model._data["propensity_score"]
    strata = ((ps.rank(ascending=True) / len(ps)) * 5).round(0)
    smaller = model._data["treatment"].groupby(strata).agg(lambda t: min((t == 1).sum(), (t == 0).sum()))
    got = e2_dropped_strata(data, adj)
    assert got == dict(n_strata=len(smaller), n_dropped=int((smaller <= 1).sum()))
    assert 0 <= got["n_dropped"] <= got["n_strata"] <= 6
