"""Smoke test and nuisance quality (spec §6.4, §6.6, §6.12; ticket C8).

The seeds and the sampler are rebuilt here from the spec text, not from the toolkit's helpers. The smoke test
runs for real on the four smoke units with two fast estimators (E6, and E8 for the C-proxy unit), and in
process with a fake `run_unit`, so the tests can see what each worker gets."""
import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from answerkey import toolkit
from answerkey.toolkit import (ADJUSTMENT_SETS, FROZEN, N_DRAWS, OSRCT_DRAWS, SMOKE, SMOKE_CHILDREN,
                               UNIT_SCENARIOS, check_ci_paths, complete_cases, load_data, nuisance_quality,
                               project_runtime, results_path, shared_propensity, smoke_draw, smoke_test, targeting_p,
                               unit_inputs, with_features)


@pytest.fixture(scope="module")
def df():
    return load_data(verbose=False)


def spec_child(index):
    return np.random.SeedSequence(20261208).spawn(160)[index]


def spec_seed(index):
    return int(spec_child(index).generate_state(1)[0] % 2**31)


def test_smoke_children_and_budget_follow_the_spec():
    assert SMOKE_CHILDREN == {"A": 150, "B": 151, "C": 152, "Cproxy": 152}
    assert toolkit.RUN_BUDGET_H == 4


@pytest.mark.parametrize("scenario, child", [("A", 150), ("B", 151), ("C", 152)])
def test_a_smoke_unit_is_its_childs_spec_draw(df, scenario, child):
    cc = complete_cases(df)
    p = np.asarray(targeting_p(cc, scenario), dtype=float)
    u = np.random.default_rng(spec_child(child)).random(48_899)
    keep = np.where(cc["treatment"].to_numpy() == 1, u < p / 2, u < 1 - p)
    data, p_kept, draw_seed = smoke_draw(df, scenario)
    assert draw_seed == spec_seed(child)
    pd.testing.assert_frame_equal(data, with_features(cc)[keep].reset_index(drop=True))
    np.testing.assert_array_equal(p_kept, p[keep])


def test_the_cproxy_smoke_unit_reuses_cs_mask_and_seed(df):
    c, cproxy = smoke_draw(df, "C"), smoke_draw(df, "Cproxy")
    pd.testing.assert_frame_equal(c[0], cproxy[0])
    np.testing.assert_array_equal(c[1], cproxy[1])
    assert c[2] == cproxy[2]


def test_no_smoke_seed_is_a_production_seed():
    with np.load(results_path(OSRCT_DRAWS, dev=False)) as f:
        production = set(f["draw_seed"].ravel().tolist())
    assert len(production) == 3 * N_DRAWS
    assert not {spec_seed(i) for i in (150, 151, 152)} & production


@pytest.mark.parametrize("scenario", ["A", "Cproxy"])
def test_unit_inputs_sends_a_smoke_unit_to_its_smoke_draw(df, scenario):
    data, adj, p_true, draw_seed = unit_inputs(df, scenario, SMOKE)
    expected = smoke_draw(df, scenario)
    assert adj == ADJUSTMENT_SETS[scenario] and draw_seed == expected[2]
    pd.testing.assert_frame_equal(data, expected[0])
    np.testing.assert_array_equal(p_true, expected[1])


def test_the_projection_is_the_spec_formula():
    seconds = {"A": 60.0, "B": 90.0, "C": 150.0, "Cproxy": 30.0}  # mean 100, median 90
    assert project_runtime(seconds, 9) == pytest.approx((150 * 100 + 50 * 30) / 9 / 3600)


def row(estimator, lo=np.nan, estimate=0.4, hi=np.nan, se=np.nan):
    return dict(scenario="A", estimator=estimator, ci_lo_pp=lo, estimate_pp=estimate, ci_hi_pp=hi, se_pp=se)


def test_the_ci_paths_pass_when_only_the_four_candidates_have_intervals():
    ids = ["R0", "R1", "R2", "E1", "E2", "E3", "E4", "E5", "E5d", "E6", "E7", "E8", "E9", "E10", "E11", "E12"]
    rows = [row(e, 0.1, 0.4, 0.7, 0.15) if e in ("E1", "E8", "E9", "E10") else row(e) for e in ids]
    assert check_ci_paths(rows) == []


@pytest.mark.parametrize("bad", [
    row("E8"),                                # a candidate without a CI
    row("E9", 0.1, 0.4, np.nan, 0.15),        # half a CI
    row("E10", 0.5, 0.4, 0.7, 0.05),          # the estimate outside its CI
    row("E8", 0.4, 0.4, 0.7, 0.15),           # the estimate on the CI's edge
    row("E9", -np.inf, 0.4, np.inf, np.inf),  # an infinite CI and SE
    row("E1", 0.1, 0.4, 0.7, np.nan),         # no SE
    row("E1", 0.1, 0.4, 0.7, 0.0),            # a zero SE
    row("E6", 0.1, 0.4, 0.7, 0.15),           # a non-candidate with a CI
    row("E12", se=0.01),                      # a non-candidate with an SE
])
def test_each_broken_ci_path_is_reported(bad):
    assert len(check_ci_paths([bad])) == 1


def test_the_smoke_test_needs_every_estimator(monkeypatch):
    monkeypatch.delitem(toolkit.ESTIMATORS, "E1")
    with pytest.raises(RuntimeError, match="E1"):
        smoke_test()


def test_the_smoke_test_times_the_four_real_units_and_projects_them():
    times, hours = smoke_test(n_workers=7, estimators=["E6", "E8"])
    assert list(times.columns) == list(UNIT_SCENARIOS)
    assert list(times.index) == ["E6", "E8", "other (propensity, diagnostics, data)", "unit total"]
    assert np.isnan(times.loc["E6", "Cproxy"]) and times.loc["E8"].notna().all()
    assert (times.loc["other (propensity, diagnostics, data)"] > 0).all()
    totals = times.loc["unit total"]
    assert hours == pytest.approx((150 * totals[["A", "B", "C"]].mean() + 50 * totals["Cproxy"]) / 7 / 3600)


@pytest.fixture
def in_process(monkeypatch):
    """smoke_test with an in-process Parallel and a fake run_unit, so the test sees what each worker gets."""
    seen = {"units": []}

    class FakeParallel:
        def __init__(self, **kwargs):
            seen["env"] = {v: toolkit.os.environ.get(v) for v in toolkit.THREAD_VARIABLES}
            seen["kwargs"] = kwargs

        def __call__(self, tasks):
            return [f(*args, **kwargs) for f, args, kwargs in tasks]

    def fake_run_unit(scenario, d, estimators, code_hash):
        seen["units"].append((scenario, d))
        rows = []
        for e in estimators:
            has_ci = e in ("E1", "E8", "E9", "E10") or e == seen.get("bad")
            ci = dict(ci_lo_pp=0.1, ci_hi_pp=0.7, se_pp=0.15) if has_ci else dict(ci_lo_pp=np.nan, ci_hi_pp=np.nan,
                                                                                se_pp=np.nan)
            rows.append(dict(scenario=scenario, estimator=e, estimate_pp=0.4, runtime_s=0.0, **ci))
        return rows, None

    for v in toolkit.THREAD_VARIABLES:
        monkeypatch.setenv(v, "8")
    monkeypatch.setattr(toolkit, "Parallel", FakeParallel)
    monkeypatch.setattr(toolkit, "run_unit", fake_run_unit)
    monkeypatch.setattr(toolkit.os, "cpu_count", lambda: 10)
    return seen


def test_the_smoke_test_sets_the_threads_first_and_runs_the_smoke_units(in_process, capsys):
    times, hours = smoke_test(estimators=["E6", "E8"])
    assert in_process["env"] == {v: "1" for v in toolkit.THREAD_VARIABLES}
    assert in_process["kwargs"]["backend"] == "loky"
    assert sorted(in_process["units"]) == sorted((s, SMOKE) for s in UNIT_SCENARIOS)
    totals = times.loc["unit total"]
    assert hours == pytest.approx((150 * totals[["A", "B", "C"]].mean() + 50 * totals["Cproxy"]) / 9 / 3600)
    assert "n_workers = 9" in capsys.readouterr().out


def test_the_smoke_test_flags_a_projection_over_budget(in_process, monkeypatch, capsys):
    monkeypatch.setattr(toolkit, "project_runtime", lambda *args: 4.5)
    smoke_test(estimators=["E8"])
    assert "OVER BUDGET" in capsys.readouterr().out
    monkeypatch.setattr(toolkit, "project_runtime", lambda *args: 3.5)
    smoke_test(estimators=["E8"])
    assert "OVER BUDGET" not in capsys.readouterr().out


def test_the_smoke_test_stops_on_a_broken_ci_path(in_process):
    in_process["bad"] = "E6"  # a non-candidate that returns a CI
    with pytest.raises(AssertionError, match="E6"):
        smoke_test(estimators=["E6", "E8"])


def test_nuisance_quality_uses_the_diagnostics_models_on_child_150(df):
    q = nuisance_quality(df)
    data, _, draw_seed = smoke_draw(df, "A")
    X = data[list(ADJUSTMENT_SETS["A"])].to_numpy(dtype=float)
    T, Y = data["treatment"].to_numpy(), data["gave"].to_numpy(dtype=float)
    assert q["n_kept"] == len(data)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=draw_seed)
    raw = cross_val_predict(LGBMRegressor(**FROZEN, random_state=draw_seed), np.column_stack([X, T]), Y, cv=splitter)
    y_hat = np.clip(raw, 1e-6, 1 - 1e-6)
    assert q["outcome_brier"] == pytest.approx(np.mean((Y - y_hat) ** 2), rel=1e-12)
    assert q["outcome_log_loss"] == pytest.approx(-np.mean(Y * np.log(y_hat) + (1 - Y) * np.log(1 - y_hat)), rel=1e-9)
    assert q["outcome_share_clipped"] == np.mean((raw < 1e-6) | (raw > 1 - 1e-6))
    assert q["outcome_brier"] / q["outcome_brier_constant"] == pytest.approx(
        toolkit._brier_ratio_cv(X, T, Y, draw_seed), rel=1e-12)
    y_bar = Y.mean()
    assert q["outcome_brier_constant"] == pytest.approx(y_bar * (1 - y_bar))
    assert q["outcome_log_loss_constant"] == pytest.approx(-(y_bar * np.log(y_bar) + (1 - y_bar) * np.log(1 - y_bar)))
    assert q["propensity_auc"] == pytest.approx(roc_auc_score(T, shared_propensity(X, T, draw_seed)), rel=1e-12)
