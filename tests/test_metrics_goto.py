"""The §6.8 metrics and the §6.9 go-to rule (ticket C10), on toy inputs with known answers."""
import numpy as np
import pandas as pd
import pytest

from answerkey import toolkit
from answerkey.toolkit import CANDIDATES, KEY_UNITS, TIE_BAND_PP, goto, metrics_keys, metrics_table, record_key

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


def test_scores_use_only_a_and_b_and_c_does_not_enter_the_choice():
    """C's RMSEs differ by candidate and would flip the ranking if they entered the score."""
    spec = {**both("E1", 0.50, 0.50), **both("E8", 0.40, 0.40), **both("E9", 0.45, 0.45), **both("E10", 0.9, 0.9)}
    spec.update({("C", "E1"): (0.1, 0.0, True), ("C", "E8"): (9.9, 0.0, False), ("C", "E9"): (0.1, 0.0, True),
                 ("C", "E10"): (0.1, 0.0, True)})
    g = goto(toy_metrics(spec))
    assert g["scores"] == pytest.approx({"E1": 0.50, "E8": 0.40, "E9": 0.45, "E10": 0.90})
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


EST = np.linspace(-1, 1, 50)
SD = EST.std(ddof=1)


def only_coverage_fails():
    """Bias 0 and SE ratio 1.2, but the 10 draws farthest from the truth get tiny intervals: coverage 80%."""
    se = np.full(50, (60 * SD - 0.1) / 40)
    se[np.argsort(-np.abs(EST))[:10]] = 0.01
    return EST, se


@pytest.mark.parametrize("case", ["seratio", "bias", "coverage"])
def test_pass_all_fails_when_any_single_criterion_fails(case):
    est, se = {"seratio": (EST, 2 * SD), "bias": (EST + 0.2, 1.5 * SD), "coverage": only_coverage_fails()}[case]
    m = metrics_table(rows("A", "E8", est, se), truth_pp=0.0).loc[("A", "E8")]
    failed = {"bias": not bool(m.pass_bias), "coverage": not bool(m.pass_cov), "seratio": not bool(m.pass_seratio)}
    assert [k for k, v in failed.items() if v] == [case]
    assert not bool(m.pass_all)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("k, flag", [(1.5, True), (2.5, False), (-1.5, True)])
def test_borderline_bias_means_within_two_mc_ses_of_the_band_for_either_sign(sign, k, flag):
    mcse = SD / np.sqrt(50)
    m = metrics_table(rows("A", "E2", sign * (TIE_BAND_PP + k * mcse) + EST), truth_pp=0.0).loc[("A", "E2")]
    assert bool(m.borderline_bias) is flag


@pytest.mark.parametrize("n_miss, flag", [(5, True), (1, False), (0, False)])
def test_borderline_coverage_is_measured_against_90_percent(n_miss, flag):
    est = np.r_[np.linspace(-0.5, 0.5, 50 - n_miss), np.full(n_miss, 5.0)]
    m = metrics_table(rows("A", "E8", est, 1 / Z), truth_pp=0.0).loc[("A", "E8")]
    assert m.coverage_pct == pytest.approx(100 * (50 - n_miss) / 50)
    assert bool(m.borderline_cov) is flag


@pytest.mark.parametrize("ratio, flag", [(0.95, True), (1.25, False), (1.55, True)])
def test_borderline_se_ratio_checks_both_thresholds(ratio, flag):
    m = metrics_table(rows("A", "E9", EST, ratio * SD), truth_pp=0.0).loc[("A", "E9")]
    assert bool(m.borderline_seratio) is flag


def test_a_failed_candidate_draw_drops_out_of_every_mc_se():
    est = EST.copy()
    est[0] = np.nan
    m = metrics_table(rows("A", "E8", est, 0.8 * SD), truth_pp=0.0).loc[("A", "E8")]
    x = est[1:]
    cov = np.mean(np.abs(x) <= Z * 0.8 * SD)
    assert m.n_draws == 49 and 0 < cov < 1
    assert m.coverage_pct == pytest.approx(100 * cov)
    assert m.mcse_bias_pp == pytest.approx(x.std(ddof=1) / np.sqrt(49))
    assert m.mcse_cov_pct == pytest.approx(100 * np.sqrt(cov * (1 - cov) / 49))
    assert m.se_ratio == pytest.approx(0.8 * SD / x.std(ddof=1))
    assert m.mcse_seratio == pytest.approx(m.se_ratio / np.sqrt(2 * 48))


def test_a_blank_ci_leaves_the_estimate_in_but_coverage_uses_the_draws_with_a_ci():
    d = rows("A", "E8", EST, 0.8 * SD)
    d.loc[0, ["ci_lo_pp", "ci_hi_pp", "se_pp"]] = np.nan
    m = metrics_table(d, truth_pp=0.0).loc[("A", "E8")]
    x = EST[1:]
    cov = np.mean(np.abs(x) <= Z * 0.8 * SD)
    assert m.n_draws == 50
    assert m.coverage_pct == pytest.approx(100 * cov)
    assert m.mcse_cov_pct == pytest.approx(100 * np.sqrt(cov * (1 - cov) / 49))
    assert m.se_ratio == pytest.approx(0.8)  # the reported SE over the 49 draws with a CI, the SD over all 50
    assert m.mcse_seratio == pytest.approx(0.8 / np.sqrt(98))


def test_a_blank_se_is_rebuilt_from_its_ci():
    d = rows("A", "E9", EST, 1.2 * SD)
    d["se_pp"] = np.nan
    assert metrics_table(d, truth_pp=0.0).loc[("A", "E9"), "se_ratio"] == pytest.approx(1.2)


def test_e10_can_be_the_primary():
    m = toy_metrics({**both("E1", 0.30, 0.30), **both("E8", 0.90, 0.90), **both("E9", 0.90, 0.90),
                     **both("E10", 0.35, 0.35)})
    assert (goto(m)["primary"], goto(m)["co"]) == ("E10", "E1")


def test_the_co_go_to_does_not_prefer_e8_to_e10():
    m = toy_metrics({**both("E1", 0.32, 0.32), **both("E8", 0.30, 0.30), **both("E9", 0.34, 0.34),
                     **both("E10", 0.90, 0.90)})
    assert (goto(m)["primary"], goto(m)["co"]) == ("E8", "E1")


def test_pct_bias_removed_takes_absolute_values_and_the_naive_mean():
    """E2 overshoots below the truth, and R0's median (1.4) differs from its mean (2.0)."""
    naive, e2 = np.array([1.0, 1.4, 3.6]), np.array([0.0, 0.2, 0.4])
    m = metrics_table(pd.concat([rows("A", "R0", naive), rows("A", "E2", e2)]), truth_pp=0.4)
    assert m.loc[("A", "E2"), "pct_bias_removed"] == pytest.approx(87.5)


def test_cproxy_uses_c_s_naive_mean():
    draws = pd.concat([rows("C", "R0", np.array([1.0, 3.0])), rows("Cproxy", "E8", np.array([0.0, 1.2]), 0.3)])
    assert metrics_table(draws, truth_pp=0.4).loc[("Cproxy", "E8"), "pct_bias_removed"] == pytest.approx(87.5)


@pytest.mark.parametrize("sign", [1, -1])
def test_a_bias_of_exactly_the_tie_band_passes(sign):
    m = metrics_table(rows("A", "E2", np.full(5, sign * TIE_BAND_PP)), truth_pp=0.0).loc[("A", "E2")]
    assert abs(m.bias_pp) == TIE_BAND_PP and bool(m.pass_bias)


@pytest.mark.parametrize("ratio", [0.9, 1.6])
def test_an_se_ratio_of_exactly_0_9_or_1_6_passes(ratio):
    est = np.array([-1.0, -1.0, 0.0, 1.0, 1.0])  # SD exactly 1
    m = metrics_table(rows("A", "E9", est, ratio), truth_pp=0.0).loc[("A", "E9")]
    assert m.se_ratio == ratio and bool(m.pass_seratio)


def test_a_score_exactly_one_tie_band_behind_is_in_the_band():
    m = toy_metrics({**both("E1", 0.90, 0.90), **both("E8", 0.0, 0.0), **both("E9", TIE_BAND_PP, TIE_BAND_PP),
                     **both("E10", 0.90, 0.90)})
    assert (goto(m)["primary"], goto(m)["co"]) == ("E8", "E9")


def test_a_candidate_without_any_ci_gets_na_flags_instead_of_a_crash():
    m = metrics_table(rows("A", "E10", EST, np.nan), truth_pp=0.0).loc[("A", "E10")]
    assert np.isnan(m.coverage_pct) and np.isnan(m.se_ratio)
    assert pd.isna(m.pass_cov) and pd.isna(m.pass_seratio) and pd.isna(m.pass_all)


def test_an_estimator_with_no_estimates_gets_na_flags():
    m = metrics_table(rows("A", "E9", np.full(50, np.nan), np.nan), truth_pp=0.0).loc[("A", "E9")]
    assert m.n_draws == 0 and np.isnan(m.bias_pp)
    assert pd.isna(m.pass_bias) and pd.isna(m.borderline_bias) and pd.isna(m.pass_all)


def test_a_zero_sd_gives_no_se_ratio():
    m = metrics_table(rows("A", "E8", np.full(10, 0.45), 0.2), truth_pp=0.45).loc[("A", "E8")]
    assert np.isnan(m.se_ratio) and pd.isna(m.pass_seratio) and pd.isna(m.borderline_seratio)


def test_duplicate_rows_and_empty_input_raise():
    with pytest.raises(ValueError, match="duplicate"):
        metrics_table(pd.concat([rows("A", "E8", EST, SD), rows("A", "E8", EST[:5], SD)]))
    with pytest.raises(ValueError, match="no A, B, C or Cproxy rows"):
        metrics_table(rows("RCT", "E8", [0.45], 0.2))


def test_goto_says_which_candidates_it_could_not_score(capsys):
    spec = {**both("E8", 0.40, 0.40), **both("E9", 0.45, 0.45), **both("E10", 0.90, 0.90)}
    g = goto(toy_metrics(spec))
    assert "E1" in capsys.readouterr().out and "E1" not in g["scores"]
    with pytest.raises(ValueError):
        goto(toy_metrics({("C", "E8"): (0.4, 0.0, True)}))


def test_unstack_keeps_the_scenario_and_estimator_order():
    draws = pd.concat([rows(s, e, EST, SD) for s in ("B", "A") for e in ("E10", "E2", "R0", "E1")])
    wide = metrics_table(draws).mean_pp.unstack("scenario")
    assert list(wide.index) == ["R0", "E1", "E2", "E10"] and list(wide.columns) == ["A", "B"]


def key_draws():
    """R0, E2 and E8 in A, B and C, and E8 alone in C-proxy. In C the first two rows (R0, E2) lost their last draw,
    so C's completed draws (the max) are E8's 6, while the first row, the median and the rounded mean give 5."""
    rng = np.random.default_rng(7)
    parts = []
    for s in ("A", "B", "C"):
        for est, centre in (("R0", 2.0), ("E2", 0.6)):
            x = centre + rng.normal(0, 0.3, 6)
            parts.append(rows(s, est, np.r_[x[:5], np.nan] if s == "C" else x))
        parts.append(rows(s, "E8", 0.45 + rng.normal(0, 0.3, 6), 0.3))
    parts.append(rows("Cproxy", "E8", 0.9 + rng.normal(0, 0.3, 6), 0.3))
    return pd.concat(parts)


NO_GOTO = dict(primary=None, co=None, fallback=None, scores={})


def test_metrics_keys_name_and_value_every_metric():
    m = metrics_table(key_draws())
    listed = metrics_keys(m, NO_GOTO)
    keys = {k: (v, unit) for k, v, unit in listed}
    assert len(keys) == len(listed)  # no key twice
    for (s, e), row in m.iterrows():
        tag = f"{s.lower()}_{e.lower()}"
        assert keys[f"bias_{tag}_pp"] == (pytest.approx(row.bias_pp, rel=1e-12), "pp")
        assert keys[f"mcse_bias_{tag}_pp"] == (pytest.approx(row.mcse_bias_pp, rel=1e-12), "pp")
        assert keys[f"rmse_{tag}_pp"] == (pytest.approx(row.rmse_pp, rel=1e-12), "pp")
        assert keys[f"pct_bias_removed_{tag}_pct"] == (pytest.approx(row.pct_bias_removed, rel=1e-12, abs=1e-9), "pct")
        if e == "E8":
            assert keys[f"cov_{tag}_pct"] == (pytest.approx(row.coverage_pct, rel=1e-12), "pct")
            assert keys[f"mcse_cov_{tag}_pct"] == (pytest.approx(row.mcse_cov_pct, rel=1e-12), "pct")
            assert keys[f"seratio_{tag}"] == (pytest.approx(row.se_ratio, rel=1e-12), "ratio")
            assert keys[f"mcse_seratio_{tag}"] == (pytest.approx(row.mcse_seratio, rel=1e-12), "ratio")
        else:  # exploration and reference rows have no CI, so no candidate keys
            assert not {f"cov_{tag}_pct", f"seratio_{tag}", f"mcse_cov_{tag}_pct", f"mcse_seratio_{tag}"} & set(keys)


def test_every_metrics_key_has_the_unit_its_suffix_names():
    result = dict(primary="E8", co=None, fallback=None, scores={"E8": 0.4})
    keys = metrics_keys(metrics_table(key_draws()), result)
    assert {k for k, _, _ in keys} >= {"n_draws_a_n", "naive_a_pp", "score_e8_pp", "goto_ids", "seratio_a_e8"}
    for key, _, unit in keys:
        assert key == key.lower() and unit in KEY_UNITS
        expected = next((u for sfx, u in (("_pp", "pp"), ("_pct", "pct"), ("_n", "n")) if key.endswith(sfx)),
                        "id" if key == "goto_ids" else "ratio")
        assert unit == expected, key


def test_metrics_keys_count_the_completed_draws_and_take_r0s_mean_as_naive():
    draws = key_draws()
    keys = {k: v for k, v, _ in metrics_keys(metrics_table(draws), NO_GOTO)}
    assert {k: keys[k] for k in keys if k.startswith("n_draws_")} == {
        "n_draws_a_n": 6, "n_draws_b_n": 6, "n_draws_c_n": 6, "n_draws_cproxy_n": 6}  # C: R0 and E2 5, E8 6
    for s in ("A", "B", "C"):
        r0 = draws[(draws.scenario == s) & (draws.estimator == "R0")].estimate_pp
        assert keys[f"naive_{s.lower()}_pp"] == pytest.approx(r0.mean(), rel=1e-12)
    assert keys["naive_cproxy_pp"] == keys["naive_c_pp"]  # §6.4: C-proxy's naive estimate is C's


def test_a_naive_mean_that_cannot_be_computed_is_left_out():
    draws = key_draws()
    draws.loc[(draws.scenario == "B") & (draws.estimator == "R0"), "estimate_pp"] = np.nan
    keys = {k for k, _, _ in metrics_keys(metrics_table(draws), NO_GOTO)}
    assert "naive_b_pp" not in keys and "naive_a_pp" in keys
    assert "pct_bias_removed_b_e2_pct" not in keys  # B has no naive mean to compare with


@pytest.mark.parametrize("result, ids", [
    (dict(primary="E9", co="E8", fallback=None), "E9;E8"),
    (dict(primary="E10", co=None, fallback=None), "E10"),
    (dict(primary="E9", co=None, fallback="E8"), "E9"),
    (dict(primary=None, co=None, fallback="E8"), ""),  # nobody passed: the least-bad method is not a go-to
    (dict(primary=None, co=None, fallback=None), ""),
])
def test_goto_ids_lists_the_go_to_primary_first_and_never_the_fallback(result, ids):
    keys = {k: (v, unit) for k, v, unit in metrics_keys(metrics_table(key_draws()), {**result, "scores": {}})}
    assert keys["goto_ids"] == (ids, "id")


def test_scores_become_keys_unrounded_and_an_unscorable_candidate_is_left_out():
    scores = {"E1": 0.512345678, "E8": 0.412345678, "E9": 0.391234567, "E10": np.nan}
    keys = {k: v for k, v, _ in metrics_keys(metrics_table(key_draws()), {**NO_GOTO, "scores": scores})}
    assert {k: v for k, v in keys.items() if k.startswith("score_")} == {
        "score_e1_pp": 0.512345678, "score_e8_pp": 0.412345678, "score_e9_pp": 0.391234567}


def end_to_end_metrics(shift=None):
    """The draws of test_end_to_end_from_draws: E9 and E1 pass, E8's intervals are too narrow, E10 is biased."""
    shift = shift or {"E1": 0.05, "E8": 0.0, "E9": 0.0, "E10": 0.6}
    rng = np.random.default_rng(1)
    parts = []
    for scen in ("A", "B"):
        for est, se_scale in (("E1", 1.3), ("E8", 0.5), ("E9", 1.3), ("E10", 1.3)):
            noise = rng.normal(0, 0.2, 50)
            x = 0.45 + shift[est] + noise - noise.mean()
            parts.append(rows(scen, est, x, se_scale * x.std(ddof=1)))
    return metrics_table(pd.concat(parts))


def recorded(monkeypatch, tmp_path, metrics):
    monkeypatch.setattr(toolkit, "results_path", lambda name, dev=None: tmp_path / name)
    keys = metrics_keys(metrics, goto(metrics))
    for key, value, unit in keys:
        record_key(key, value, unit, "test")
    table = pd.read_csv(tmp_path / "key_numbers.csv").set_index("key")
    assert len(table) == len(keys)
    return table


def test_metrics_keys_go_through_record_key(monkeypatch, tmp_path):
    metrics = end_to_end_metrics()
    table = recorded(monkeypatch, tmp_path, metrics)
    assert table.loc["goto_ids", "value"] == "E9;E1" and table.loc["goto_ids", "unit"] == "id"
    assert float(table.loc["n_draws_a_n", "value"]) == 50
    assert float(table.loc["bias_b_e10_pp", "value"]) == pytest.approx(metrics.loc[("B", "E10"), "bias_pp"], rel=1e-12)
    for e, score in goto(metrics)["scores"].items():
        assert float(table.loc[f"score_{e.lower()}_pp", "value"]) == pytest.approx(score, rel=1e-12)


def test_with_no_passer_goto_ids_is_recorded_empty(monkeypatch, tmp_path):
    metrics = end_to_end_metrics({"E1": 0.5, "E8": 0.0, "E9": 0.5, "E10": 0.6})  # E1 and E9 now fail on bias
    assert goto(metrics)["primary"] is None and goto(metrics)["fallback"] is not None
    table = recorded(monkeypatch, tmp_path, metrics)
    assert "goto_ids" in table.index and pd.isna(table.loc["goto_ids", "value"])  # the row exists; "" reads as NaN
