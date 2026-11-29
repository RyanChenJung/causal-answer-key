"""The §4.2 interaction screen (ticket A2): centred design, HC2, Holm, joint HC2 F-test, pilot values."""
import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

from answerkey.toolkit import (CORE_COVARIATES, FEATURES, centred_covariates, complete_cases, interaction_screen,
                               load_data, with_features)


@pytest.fixture(scope="module")
def cc():
    return complete_cases(load_data(verbose=False))


@pytest.fixture(scope="module")
def screen(cc):
    return interaction_screen(cc)


def test_centred_design_is_float64_and_centred_at_the_complete_case_means(cc):
    design = centred_covariates(cc)
    assert list(design.columns) == ["gave", "treatment"] + [f"{c}_c" for c in CORE_COVARIATES]
    assert (design.dtypes == np.float64).all() and len(design) == len(cc)
    for c in CORE_COVARIATES:
        raw = cc[c].to_numpy(dtype=float)
        np.testing.assert_array_equal(design[f"{c}_c"], raw - raw.mean())
        assert abs(design[f"{c}_c"].mean()) < 1e-9 * max(1.0, raw.std())


def test_screen_reproduces_the_pilot(screen):
    """Spec §4.2 pilot: only T:red0 survives Holm (adjusted p = 0.013); joint F p = 0.069."""
    table, joint_p = screen
    assert list(table.index) == CORE_COVARIATES
    assert list(table.index[table.p_holm < 0.05]) == ["red0"]
    assert round(table.loc["red0", "p_holm"], 3) == 0.013
    assert round(joint_p, 3) == 0.069


def test_log_feature_screen_reproduces_the_pilot_sensitivity_row(cc):
    """Spec §4.2: with the §6.2 log features the joint F p is 0.024."""
    table, joint_p = interaction_screen(with_features(cc), FEATURES)
    assert round(joint_p, 3) == 0.024
    assert list(table.index[table.p_holm < 0.05]) == ["red0"]
    assert round(table.loc["log_freq", "p_holm"], 3) == 0.295  # Holm, not Bonferroni (0.376)


def test_screen_matches_a_literal_transcription_of_section_4_2(cc, screen):
    """The ticket's call written out: HC2 OLS with every interaction, Holm on the 8 p-values, f_test on that fit."""
    table, joint_p = screen
    d = cc[["gave", "treatment"]].astype(float).reset_index(drop=True)
    for c in CORE_COVARIATES:
        d[c + "_c"] = cc[c].to_numpy(float) - cc[c].to_numpy(float).mean()
    rhs = " + ".join(c + "_c" for c in CORE_COVARIATES)
    rhs_int = " + ".join(f"treatment:{c}_c" for c in CORE_COVARIATES)
    fit = smf.ols(f"gave ~ treatment + {rhs} + {rhs_int}", d).fit(cov_type="HC2")
    names = [f"treatment:{c}_c" for c in CORE_COVARIATES]
    np.testing.assert_allclose(table.coef_pp, 100 * fit.params[names], rtol=1e-10)
    np.testing.assert_allclose(table.p_hc2, fit.pvalues[names], rtol=1e-10)
    np.testing.assert_allclose(table.p_holm, multipletests(fit.pvalues[names], method="holm")[1], rtol=1e-10)
    # Joint test by hand: Wald F = (Rb)'(R V R')^-1 (Rb) / q with the HC2 covariance V, on F(q, n - k).
    b, V = fit.params[names].to_numpy(), fit.cov_params().loc[names, names].to_numpy()
    F = b @ np.linalg.solve(V, b) / len(names)
    assert joint_p == pytest.approx(stats.f.sf(F, len(names), fit.df_resid), rel=1e-8)
    assert fit.cov_type == "HC2"


def test_joint_test_uses_the_hc2_covariance_not_the_classical_one(cc, screen):
    _, joint_p = screen
    d = centred_covariates(cc)
    rhs = " + ".join(f"{c}_c" for c in CORE_COVARIATES)
    classical = smf.ols(f"gave ~ treatment * ({rhs})", d).fit()
    hypothesis = ", ".join(f"treatment:{c}_c = 0" for c in CORE_COVARIATES)
    assert abs(float(classical.f_test(hypothesis).pvalue) - joint_p) > 1e-4


def test_screen_flags_a_planted_interaction_and_nothing_else():
    """Toy RCT: the effect rises 0.8 pp per SD of x1; x2 and x3 carry no interaction. The interaction's SE
    is about 0.1 pp at this n, so the tolerance is about 4 SE."""
    rng = np.random.default_rng(20261208)
    n = 200_000
    x = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.binomial(1, 0.5, size=n)})
    t = rng.binomial(1, 2 / 3, size=n)
    p = 0.05 + t * (0.01 + 0.008 * x.x1.clip(-4, 4))  # clip keeps p in (0, 1); |x1| > 4 is about 1 in 16,000
    toy = x.assign(treatment=t, gave=rng.binomial(1, p))
    table, joint_p = interaction_screen(toy, ["x1", "x2", "x3"])
    assert list(table.index[table.p_holm < 0.05]) == ["x1"]
    assert table.loc["x1", "coef_pp"] == pytest.approx(0.8, abs=0.4)
    assert joint_p < 0.001


def hand_holm(p):
    """Holm step-down: sort, multiply the i-th smallest by (m - i), take the running max, cap at 1."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out


def test_holm_family_is_the_interactions_only_even_without_an_average_effect():
    """With no average effect, a family that also held the treatment main effect would change the adjustment."""
    rng = np.random.default_rng(20261208)
    n = 200_000
    x = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.binomial(1, 0.5, size=n)})
    t = rng.binomial(1, 2 / 3, size=n)
    toy = x.assign(treatment=t, gave=rng.binomial(1, 0.05 + t * 0.008 * x.x1.clip(-4, 4)))
    table, _ = interaction_screen(toy, ["x1", "x2", "x3"])
    np.testing.assert_allclose(table.p_holm, hand_holm(table.p_hc2), rtol=1e-12)


def test_screen_does_not_depend_on_the_row_order_or_index(cc, screen):
    table, joint_p = screen
    shuffled_table, shuffled_p = interaction_screen(cc.sample(frac=1, random_state=20261208))
    pd.testing.assert_frame_equal(shuffled_table, table, rtol=1e-8)
    assert shuffled_p == pytest.approx(joint_p, rel=1e-8)
