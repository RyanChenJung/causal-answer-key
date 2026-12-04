"""RCT unit test (spec §6.11, §13 CI; ticket C6).

Every estimator, run fresh on the untargeted RCT, must land within `TIE_BAND_PP` of `TRUTH_PP`, and the DoWhy
route must reproduce E8 and E9 there. Nothing is read from `results/`: the unit is rebuilt from the data file
exactly as the production loop builds it (`unit_inputs`, one shared propensity, a fresh copy of the rows per
estimator). Estimators that are not registered yet are skipped, as in `test_estimators.py`."""
import numpy as np
import pytest

from answerkey.toolkit import (ADJUSTMENT_SETS, ESTIMATOR_IDS, ESTIMATORS, FEATURES, SEED, TIE_BAND_PP, TRUTH_PP,
                               econml_route, load_data, shared_propensity, unit_inputs)

_rows = {}  # est_id -> its RCT row, so the route test reuses the direct fits


@pytest.fixture(scope="module")
def rct():
    data, adj, p_true, seed = unit_inputs(load_data(verbose=False), "RCT", 0)
    X, T = data[list(adj)].to_numpy(dtype=float), data["treatment"].to_numpy()
    return data, adj, p_true, seed, shared_propensity(X, T, seed)


def rct_row(rct, est_id):
    if est_id not in _rows:
        data, adj, p_true, seed, e_hat = rct
        _rows[est_id] = ESTIMATORS[est_id](data.copy(), adj, seed, p_true=p_true, e_hat=e_hat)
    return _rows[est_id]


def test_the_rct_unit_is_the_complete_cases_with_features_and_the_spec_seed(rct):
    data, adj, p_true, seed, _ = rct
    assert len(data) == 48_899
    assert list(adj) == FEATURES == ADJUSTMENT_SETS["RCT"]
    assert seed == SEED == 20261208
    assert np.allclose(p_true, 2 / 3)


@pytest.mark.parametrize("est_id", ESTIMATOR_IDS)
def test_every_estimator_recovers_the_answer_key_on_the_rct(rct, est_id):
    if est_id not in ESTIMATORS:
        pytest.skip(f"{est_id} is not registered yet")
    estimate = rct_row(rct, est_id)["estimate_pp"]
    assert abs(estimate - TRUTH_PP) <= TIE_BAND_PP, (
        f"{est_id}: {estimate:.4f} pp on the RCT, truth {TRUTH_PP:.4f} ± {TIE_BAND_PP} pp")


@pytest.mark.parametrize("est_id", ["E8", "E9"])
def test_the_dowhy_route_reproduces_e8_and_e9_on_the_rct(rct, est_id):
    data, adj, _, seed, _ = rct
    _, _, estimate = econml_route(est_id, data.copy(), adj, seed)  # asserts |route - direct| < 1e-9 itself
    assert abs(100 * estimate.value - rct_row(rct, est_id)["estimate_pp"]) < 1e-7
