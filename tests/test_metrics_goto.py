"""The §6.8 metrics and the §6.9 go-to rule (ticket C10), on toy inputs with known answers."""
import numpy as np
import pandas as pd
import pytest

from answerkey.toolkit import CANDIDATES, TIE_BAND_PP, goto, metrics_table

Z = 1.959964


def rows(scenario, estimator, estimates, se=None):
    """Draw rows in the benchmark_draws.csv layout; candidates get a CI of ±Z·se around each estimate."""
    estimates = np.asarray(estimates, dtype=float)
    se = np.full(len(estimates), np.nan) if se is None else np.broadcast_to(np.asarray(se, dtype=float),
                                                                            estimates.shape)
    return pd.DataFrame({"scenario": scenario, "draw": np.arange(len(estimates)), "estimator": estimator,
                         "estimate_pp": estimates, "ci_lo_pp": estimates - Z * se,
                         "ci_hi_pp": estimates + Z * se, "se_pp": se})


def test_metrics_match_the_hand_formulas():
    rng = np.random.default_rng(20261208)
    est = 0.5 + rng.normal(0, 0.4, 50)
    se = rng.uniform(0.3, 0.6, 50)
    m = metrics_table(rows("A", "E8", est, se), truth_pp=0.45).loc[("A", "E8")]
    sd = est.std(ddof=1)
    lo, hi = est - Z * se, est + Z * se
    cov = np.mean((lo <= 0.45) & (0.45 <= hi))
    assert m.n_draws == 50
    assert m.mean_pp == pytest.approx(est.mean())
    assert m.bias_pp == pytest.approx(est.mean() - 0.45)
    assert m.sd_pp == pytest.approx(sd)  # ddof = 1
    assert m.rmse_pp == pytest.approx(np.sqrt(np.mean((est - 0.45) ** 2)))
    assert m.mcse_bias_pp == pytest.approx(sd / np.sqrt(50))
    assert m.coverage_pct == pytest.approx(100 * cov)
    assert m.mcse_cov_pct == pytest.approx(100 * np.sqrt(cov * (1 - cov) / 50))
    assert m.se_ratio == pytest.approx(se.mean() / sd)
    assert m.mcse_seratio == pytest.approx(se.mean() / sd / np.sqrt(98))  # §6.8: ratio / √98 at 50 draws
    assert m.ci_width_pp == pytest.approx(np.mean(hi - lo))


def test_mc_ses_use_the_completed_draws_not_50():
    est = np.linspace(-1, 1, 20)
    m = metrics_table(rows("A", "E9", est, 0.5), truth_pp=0.0).loc[("A", "E9")]
    assert m.n_draws == 20
    assert m.mcse_bias_pp == pytest.approx(est.std(ddof=1) / np.sqrt(20))
    assert m.mcse_seratio == pytest.approx(m.se_ratio / np.sqrt(2 * 19))
    assert m.mcse_cov_pct == pytest.approx(100 * np.sqrt(m.coverage_pct / 100 * (1 - m.coverage_pct / 100) / 20))


def test_a_failed_draw_is_not_counted():
    est = np.r_[np.linspace(-1, 1, 10), np.nan]
    m = metrics_table(rows("B", "E1", est, 0.5), truth_pp=0.0).loc[("B", "E1")]
    assert m.n_draws == 10
    assert m.mean_pp == pytest.approx(0.0)


def test_pct_bias_removed_uses_the_draw_means_within_each_scenario():
    """R0's draws average 2.0 and E2's average 0.6, so 1 - |0.6 - 0.4| / |2.0 - 0.4| = 87.5%. Averaging the
    per-draw ratios instead would give a different number."""
    naive = np.array([1.0, 3.0])
    e2 = np.array([0.0, 1.2])
    draws = pd.concat([rows("A", "R0", naive), rows("A", "E2", e2), rows("B", "R0", naive + 10),
                       rows("B", "E2", e2), rows("Cproxy", "E8", e2, 0.3)])
    m = metrics_table(draws, truth_pp=0.4)
    assert m.loc[("A", "E2"), "pct_bias_removed"] == pytest.approx(87.5)
    per_draw = np.mean(100 * (1 - np.abs(e2 - 0.4) / np.abs(naive - 0.4)))
    assert not np.isclose(per_draw, 87.5)
    assert m.loc[("A", "R0"), "pct_bias_removed"] == pytest.approx(0.0)
    assert m.loc[("B", "E2"), "pct_bias_removed"] != pytest.approx(87.5)  # B has its own naive mean
    assert np.isnan(m.loc[("Cproxy", "E8"), "pct_bias_removed"])  # no R0 in C-proxy


def test_candidate_columns_are_na_for_exploration_rows():
    draws = pd.concat([rows("A", "E5", np.linspace(0, 1, 50)), rows("A", "E9", np.linspace(0, 1, 50), 0.3)])
    m = metrics_table(draws, truth_pp=0.45)
    for col in ["coverage_pct", "mcse_cov_pct", "se_ratio", "mcse_seratio", "ci_width_pp"]:
        assert np.isnan(m.loc[("A", "E5"), col]) and not np.isnan(m.loc[("A", "E9"), col])
    for col in ["pass_cov", "pass_seratio", "pass_all", "borderline_cov", "borderline_seratio"]:
        assert pd.isna(m.loc[("A", "E5"), col]) and pd.notna(m.loc[("A", "E9"), col])
    assert pd.notna(m.loc[("A", "E5"), "pass_bias"])


def test_the_rct_unit_is_left_out_and_rows_are_ordered():
    x = np.linspace(0, 1, 5)
    draws = pd.concat([rows("RCT", "E8", [0.45], 0.2), rows("B", "E9", x, 0.1), rows("A", "E9", x, 0.1),
                       rows("A", "R0", x + 1)])
    m = metrics_table(draws, truth_pp=0.45)
    assert list(m.index) == [("A", "R0"), ("A", "E9"), ("B", "E9")]


def test_coverage_of_exactly_90_percent_passes_and_89_fails():
    """45 of 50 intervals cover the truth (CI ±1 around 0, truth 0 or a missed draw at 5)."""
    est = np.r_[np.zeros(45), np.full(5, 5.0)]
    m = metrics_table(rows("A", "E8", est, 1 / Z), truth_pp=0.0).loc[("A", "E8")]
    assert m.coverage_pct == pytest.approx(90.0) and bool(m.pass_cov)
    est = np.r_[np.zeros(44), np.full(6, 5.0)]
    assert not bool(metrics_table(rows("A", "E8", est, 1 / Z), truth_pp=0.0).loc[("A", "E8"), "pass_cov"])


@pytest.mark.parametrize("ratio, ok", [(0.9 + 1e-9, True), (0.9 - 1e-9, False), (1.6 - 1e-9, True),
                                       (1.6 + 1e-9, False), (1.2, True)])
def test_se_ratio_must_lie_between_0_9_and_1_6(ratio, ok):
    est = np.linspace(-1, 1, 50)
    m = metrics_table(rows("A", "E10", est, ratio * est.std(ddof=1)), truth_pp=0.0).loc[("A", "E10")]
    assert m.se_ratio == pytest.approx(ratio)
    assert bool(m.pass_seratio) is ok


@pytest.mark.parametrize("bias, ok", [(TIE_BAND_PP - 1e-9, True), (TIE_BAND_PP + 1e-9, False),
                                      (-(TIE_BAND_PP - 1e-9), True), (-(TIE_BAND_PP + 1e-9), False)])
def test_bias_must_be_within_the_tie_band(bias, ok):
    est = bias + np.linspace(-1, 1, 50)
    assert bool(metrics_table(rows("A", "E1", est, 0.5), truth_pp=0.0).loc[("A", "E1"), "pass_bias"]) is ok


def test_pass_all_needs_every_criterion():
    est = np.linspace(-1, 1, 50)
    sd = est.std(ddof=1)
    good = metrics_table(rows("A", "E8", est, sd), truth_pp=0.0).loc[("A", "E8")]
    assert bool(good.pass_all)
    too_narrow = metrics_table(rows("A", "E8", est, 0.5 * sd), truth_pp=0.0).loc[("A", "E8")]
    assert bool(too_narrow.pass_bias) and not bool(too_narrow.pass_all)
    biased = metrics_table(rows("A", "E8", est + 0.5, sd), truth_pp=0.0).loc[("A", "E8")]
    assert not bool(biased.pass_bias) and not bool(biased.pass_all)


def test_borderline_flags_mark_values_within_two_mc_ses_of_a_threshold():
    est = TIE_BAND_PP + np.linspace(-1, 1, 50)  # |bias| = 0.1318, MC SE about 0.08
    m = metrics_table(rows("A", "E9", est, 1.6 * est.std(ddof=1)), truth_pp=0.0).loc[("A", "E9")]
    assert bool(m.borderline_bias) and bool(m.borderline_seratio)
    tight = 3.0 + np.linspace(-0.01, 0.01, 50)  # |bias| = 3, MC SE about 0.001
    m = metrics_table(rows("A", "E9", tight, 1.2 * tight.std(ddof=1)), truth_pp=0.0).loc[("A", "E9")]
    assert not bool(m.borderline_bias) and not bool(m.borderline_seratio)


def toy_metrics(spec):
    """A metrics frame from {(scenario, estimator): (rmse, bias, pass_all)}."""
    idx = pd.MultiIndex.from_tuples(spec, names=["scenario", "estimator"])
    rmse, bias, ok = zip(*spec.values())
    return pd.DataFrame({"rmse_pp": rmse, "bias_pp": bias, "pass_all": pd.array(ok, dtype="boolean")}, index=idx)


def both(est, rmse_a, rmse_b, ok_a=True, ok_b=True, bias=0.05):
    return {("A", est): (rmse_a, bias, ok_a), ("B", est): (rmse_b, bias, ok_b)}


def test_primary_is_the_best_e8_to_e10_and_co_is_the_next_in_the_band():
    m = toy_metrics({**both("E1", 0.50, 0.50), **both("E8", 0.40, 0.44), **both("E9", 0.38, 0.40),
                     **both("E10", 0.90, 0.90)})
    g = goto(m)
    assert (g["primary"], g["co"], g["fallback"]) == ("E9", "E8", None)
    assert g["scores"]["E9"] == pytest.approx(0.39) and g["scores"]["E10"] == pytest.approx(0.90)


def test_an_e8_to_e10_in_the_band_is_preferred_over_a_better_e1():
    m = toy_metrics({**both("E1", 0.30, 0.30), **both("E8", 0.40, 0.40), **both("E9", 0.80, 0.80),
                     **both("E10", 0.90, 0.90)})
    assert (goto(m)["primary"], goto(m)["co"]) == ("E8", "E1")


def test_the_best_passer_is_primary_when_no_e8_to_e10_is_in_the_band():
    m = toy_metrics({**both("E1", 0.30, 0.30), **both("E8", 0.30 + TIE_BAND_PP + 1e-6, 0.30 + TIE_BAND_PP + 1e-6),
                     **both("E9", 0.80, 0.80), **both("E10", 0.90, 0.90)})
    assert (goto(m)["primary"], goto(m)["co"]) == ("E1", None)


def test_a_passer_just_inside_the_band_edge_is_the_co_go_to():
    m = toy_metrics({**both("E1", 0.90, 0.90), **both("E8", 0.30, 0.30),
                     **both("E9", 0.30 + TIE_BAND_PP - 1e-9, 0.30 + TIE_BAND_PP - 1e-9), **both("E10", 0.90, 0.90)})
    assert (goto(m)["primary"], goto(m)["co"]) == ("E8", "E9")


def test_a_candidate_must_pass_in_both_a_and_b():
    m = toy_metrics({**both("E1", 0.50, 0.50), **both("E8", 0.20, 0.20, ok_b=False),
                     **both("E9", 0.40, 0.40), **both("E10", 0.20, 0.20, ok_a=False)})
    assert (goto(m)["primary"], goto(m)["co"]) == ("E9", "E1")


def test_scenario_c_does_not_enter_the_choice():
    spec = {**both("E1", 0.50, 0.50), **both("E8", 0.40, 0.40), **both("E9", 0.45, 0.45), **both("E10", 0.9, 0.9)}
    spec.update({("C", e): (9.9, 5.0, False) for e in CANDIDATES})
    g = goto(toy_metrics(spec))
    assert (g["primary"], g["co"]) == ("E8", "E9")


def test_with_no_passer_the_fallback_has_the_smallest_worst_bias():
    spec = {}
    for est, (bias_a, bias_b) in {"E1": (0.1, 0.9), "E8": (0.5, 0.4), "E9": (-0.6, 0.2), "E10": (0.3, -0.7)}.items():
        spec[("A", est)] = (1.0, bias_a, False)
        spec[("B", est)] = (1.0, bias_b, False)
    g = goto(toy_metrics(spec))
    assert (g["primary"], g["co"], g["fallback"]) == (None, None, "E8")
    assert set(g["scores"]) == set(CANDIDATES)


def test_end_to_end_from_draws():
    """In A and B: E9 is unbiased with honest intervals, E1 is slightly biased (0.05 pp) but passes, E8 is unbiased
    with intervals half as wide as they should be, and E10 is biased by 0.6 pp."""
    rng = np.random.default_rng(1)
    parts = []
    for scen in ("A", "B"):
        for est, se_scale in (("E1", 1.3), ("E8", 0.5), ("E9", 1.3), ("E10", 1.3)):
            noise = rng.normal(0, 0.2, 50)
            shift = {"E1": 0.05, "E8": 0.0, "E9": 0.0, "E10": 0.6}[est]
            x = 0.45 + shift + noise - noise.mean()  # exact mean, so the bias is exactly `shift`
            parts.append(rows(scen, est, x, se_scale * x.std(ddof=1)))
    g = goto(metrics_table(pd.concat(parts)))
    assert (g["primary"], g["co"]) == ("E9", "E1")
