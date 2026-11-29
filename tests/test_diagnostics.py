"""Draw-level diagnostics (spec §6.10, §12.8; ticket C7d)."""
import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from answerkey import toolkit
from answerkey.toolkit import (ADJUSTMENT_SETS, _max_abs_smd_ipw, draw_diagnostics, load_data, load_draw,
                               shared_propensity)

COLUMNS = ["share_ps_outside", "max_abs_smd_ipw", "ps_auc_cv", "brier_ratio_cv"]


def toy_draw(n=4000, seed=0, signal=1.0):
    """Two covariates, confounded treatment with known propensity, rare outcome that depends on x1 and T."""
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.binomial(1, 0.4, size=n)
    e = 1 / (1 + np.exp(-(1.5 * x1 - 0.5)))
    t = rng.binomial(1, e)
    gave = rng.binomial(1, 1 / (1 + np.exp(-(-3.5 + signal * (1.5 * x1 + 0.5 * t)))))
    data = pd.DataFrame({"x1": x1, "x2": x2, "treatment": t.astype(np.int8), "gave": gave.astype(np.int8)})
    return data, ["x2", "x1"], np.clip(e, 0.01, 0.99)  # unsorted on purpose: the column order is pinned


def test_returns_the_section_12_8_columns_as_floats():
    data, adj, e = toy_draw()
    out = draw_diagnostics(data, adj, e, 7)
    assert list(out) == COLUMNS and all(type(v) is float for v in out.values())


def test_share_outside_counts_strictly_outside_0_05_to_0_95(monkeypatch):
    data, adj, _ = toy_draw(n=10)
    data["treatment"] = np.int8([0, 1] * 5)
    e = np.array([0.01, 0.04, 0.05, 0.5, 0.95, 0.96, 0.99, 0.3, 0.7, 0.2])  # 0.05 and 0.95 are inside
    monkeypatch.setattr(toolkit, "_brier_ratio_cv", lambda *args: 1.0)  # 10 rows are too few to cross-fit
    assert draw_diagnostics(data, adj, e, 7)["share_ps_outside"] == 0.4


def test_smd_matches_a_hand_computation():
    """Treated x1 = [1, 3] with e = [0.5, 0.25] (weights 2, 4); control x1 = [0, 2] with e = [0.5, 0.75]
    (weights 2, 4). Weighted means 14/6 and 8/6, difference 1; pooled SD √((2 + 2) / 2) = √2."""
    X = np.array([[1.0, 0.0], [3.0, 2.0], [0.0, 0.0], [2.0, 2.0]])
    T = np.array([1, 1, 0, 0])
    e = np.array([0.5, 0.25, 0.5, 0.75])
    # x2 has weighted mean 8/6 in both arms, so its SMD is 0 and x1 is the binding column.
    assert _max_abs_smd_ipw(X, T, e) == pytest.approx(1 / np.sqrt(2), rel=1e-12)


def test_hajek_weighting_with_the_true_propensity_removes_the_imbalance():
    data, adj, e = toy_draw(n=40_000)
    X, T = data[adj].to_numpy(dtype=float), data.treatment.to_numpy()
    unweighted = _max_abs_smd_ipw(X, T, np.full(len(T), 0.5))  # constant e: plain mean difference
    assert unweighted > 0.8
    assert _max_abs_smd_ipw(X, T, e) < 0.03


def test_auc_is_the_auc_of_e_hat():
    data, adj, e = toy_draw()
    assert draw_diagnostics(data, adj, e, 7)["ps_auc_cv"] == roc_auc_score(data.treatment, e)


def test_brier_ratio_separates_signal_from_noise():
    data, adj, e = toy_draw(n=8000, signal=3.0)
    assert draw_diagnostics(data, adj, e, 7)["brier_ratio_cv"] < 0.9
    noise, _, _ = toy_draw(n=8000, seed=1, signal=0.0)
    assert draw_diagnostics(noise, adj, e, 7)["brier_ratio_cv"] > 0.99


def test_brier_uses_frozen_lgbm_on_x_and_t_with_the_draw_splitter_and_clips(monkeypatch):
    data, adj, e = toy_draw()
    seen = {}

    def fake_cross_val_predict(model, XT, y, cv):
        seen.update(model=model, XT=XT, y=y, cv=cv)
        return np.where(np.arange(len(y)) % 2 == 0, -0.5, 1.5)  # outside [0, 1] on purpose

    monkeypatch.setattr(toolkit, "cross_val_predict", fake_cross_val_predict)
    ratio = draw_diagnostics(data, adj, e, 7)["brier_ratio_cv"]
    spec = dict(n_estimators=150, learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=1.0,
                colsample_bytree=1.0, verbose=-1, n_jobs=1, random_state=7)
    assert seen["model"].get_params() == LGBMRegressor(**spec).get_params()
    np.testing.assert_array_equal(seen["XT"], np.column_stack([data[adj].to_numpy(float), data.treatment]))
    np.testing.assert_array_equal(seen["y"], data.gave.to_numpy(float))
    cv = seen["cv"]
    assert isinstance(cv, StratifiedKFold) and (cv.n_splits, cv.shuffle, cv.random_state) == (5, True, 7)
    y = data.gave.to_numpy(float)
    clipped = np.where(np.arange(len(y)) % 2 == 0, 1e-6, 1 - 1e-6)
    assert ratio == pytest.approx(np.mean((y - clipped) ** 2) / np.mean((y - y.mean()) ** 2), rel=1e-12)


@pytest.fixture(scope="module", params=["A", "C"])
def real_draw(request):
    data, _, seed = load_draw(load_data(verbose=False), request.param, 0)
    adj = ADJUSTMENT_SETS[request.param]
    X, T = data[adj].to_numpy(dtype=float), data.treatment.to_numpy()
    return request.param, data, adj, seed, X, T, shared_propensity(X, T, seed)


def test_draw_0_matches_a_literal_transcription_of_section_6_10(real_draw):
    scenario, data, adj, seed, X, T, e = real_draw
    Y = data.gave.to_numpy(dtype=float)
    w = np.where(T == 1, 1 / e, 1 / (1 - e))
    t, c = T == 1, T == 0
    diff = (w[t, None] * X[t]).sum(0) / w[t].sum() - (w[c, None] * X[c]).sum(0) / w[c].sum()
    smd = np.abs(diff) / np.sqrt((X[t].var(0, ddof=1) + X[c].var(0, ddof=1)) / 2)
    model = LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=1.0,
                          colsample_bytree=1.0, verbose=-1, n_jobs=1, random_state=seed)
    y_hat = np.clip(cross_val_predict(model, np.column_stack([X, T]), Y,
                                      cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)), 1e-6, 1 - 1e-6)
    out = draw_diagnostics(data, adj, e, seed)
    assert out["share_ps_outside"] == np.mean((e < 0.05) | (e > 0.95))
    assert out["max_abs_smd_ipw"] == pytest.approx(smd.max(), rel=1e-12)
    assert out["ps_auc_cv"] == roc_auc_score(T, e)
    assert out["brier_ratio_cv"] == pytest.approx(np.mean((Y - y_hat) ** 2) / (Y.mean() * (1 - Y.mean())), rel=1e-12)
    if scenario == "A":  # spec §6.3: A is the overlap scenario, so its overlap flag (> 5%) fires
        assert out["share_ps_outside"] > 0.05 and out["ps_auc_cv"] > 0.8
    else:  # §6.10's expected story: nothing flags C
        assert out["share_ps_outside"] <= 0.05 and out["max_abs_smd_ipw"] < 0.10
