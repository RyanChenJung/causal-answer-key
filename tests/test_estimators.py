"""Shared estimator contract (spec §6.5, §12.8): every registered estimator returns the ci_row keys on a
dev draw. Estimators that are not registered yet are skipped."""
import numpy as np
import pytest

from answerkey.toolkit import (ADJUSTMENT_SETS, CANDIDATES, ESTIMATOR_IDS, ESTIMATORS, load_data, load_draw,
                               shared_propensity)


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
