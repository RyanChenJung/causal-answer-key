"""The §6.13 scoreboard tables, the cross-package table and the ~90% check (ticket D4a), on toy draws."""
import numpy as np
import pandas as pd
import pytest

from answerkey.toolkit import (CANDIDATES, ESTIMATOR_IDS, NOT_GRADED, bias_removed_check, cell_status,
                               cross_package_table, goto_table, mean_ci, metrics_table, scoreboard_compact,
                               scoreboard_keys, scoreboard_table, verdict)

Z = 1.959964
TRUTH = 0.45
NOISE = np.random.default_rng(20261208).standard_normal(50)
NOISE = (NOISE - NOISE.mean()) / NOISE.std(ddof=1)  # mean 0 and SD 1 exactly, so means and SDs are known


def rows(scenario, estimator, mean, sd=0.2, se=None, n=50):
    """n draws with the given mean and SD; candidates get a CI of ±Z·se around each estimate."""
    est = mean + sd * NOISE[:n]
    se = np.full(n, np.nan) if se is None else np.full(n, float(se))
    return pd.DataFrame({"scenario": scenario, "draw": np.arange(n), "estimator": estimator, "estimate_pp": est,
                         "ci_lo_pp": est - Z * se, "ci_hi_pp": est + Z * se, "se_pp": se})


def world(bias=None, se=0.25):
    """Every estimator in A, B and C (C-proxy: candidates), unbiased with SD 0.2 unless `bias` says otherwise."""
    bias = bias or {}
    parts = []
    for s in ("A", "B", "C", "Cproxy"):
        ids = CANDIDATES if s == "Cproxy" else ESTIMATOR_IDS
        for e in ids:
            b = bias.get((s, e), 1.0 if e == "R0" else 0.0)
            parts.append(rows(s, e, TRUTH + b, se=se if e in CANDIDATES else None))
    return pd.concat(parts, ignore_index=True)


def test_full_table_columns_and_row_order_follow_6_13():
    full = scoreboard_table(world(), truth_pp=TRUTH)
    per_scenario = [f"{s} {c}" for s in ("A", "B", "C")
                    for c in ("ATE", "95% CI", "coverage %", "SE ratio", "% bias removed")]
    assert list(full.columns) == ["Model", "Library", "Response", "Treatment", "Confounders", "Subgroups",
                                  *per_scenario, "C-proxy ATE"]
    assert list(full.index) == ["Truth", *ESTIMATOR_IDS]  # Truth, then the reference rows, on top
    assert full.loc["Truth", "A ATE"] == "0.45" and full.loc["Truth", "A 95% CI"] == ""


def test_full_table_values_come_from_the_metrics_and_the_mean_ci():
    draws = world(bias={("A", "E8"): 0.123, ("A", "E5"): -0.3})
    full = scoreboard_table(draws, truth_pp=TRUTH)
    m = metrics_table(draws, truth_pp=TRUTH)
    assert full.loc["E8", "A ATE"] == f"{TRUTH + 0.123:.2f}"
    lo, hi = TRUTH + 0.123 - Z * 0.25, TRUTH + 0.123 + Z * 0.25
    assert full.loc["E8", "A 95% CI"] == f"[{lo:.2f}, {hi:.2f}]"
    assert full.loc["E8", "A coverage %"] == f"{m.loc[('A', 'E8'), 'coverage_pct']:.1f}"
    assert full.loc["E8", "A SE ratio"] == f"{0.25 / 0.2:.2f}"
    assert full.loc["E5", "A % bias removed"] == f"{100 * (1 - 0.3 / 1.0):.1f}"
    assert full.loc["E5", "A 95% CI"] == "" and full.loc["E5", "A coverage %"] == ""  # exploration: no CI
    assert full.loc["E9", "C-proxy ATE"] == "0.45" and full.loc["E5", "C-proxy ATE"] == ""


def test_an_estimator_without_rows_gets_no_row():
    draws = world()
    full = scoreboard_table(draws[draws.estimator != "E3"], truth_pp=TRUTH)
    assert "E3" not in full.index and "E2" in full.index


def test_mean_ci_skips_draws_without_both_bounds():
    draws = world()
    hit = (draws.scenario == "A") & (draws.estimator == "E9") & (draws.draw == 0)
    draws.loc[hit, "ci_hi_pp"] = np.nan
    ok = draws[(draws.scenario == "A") & (draws.estimator == "E9") & (draws.draw > 0)]
    assert mean_ci(draws).loc[("A", "E9"), "ci_lo_pp"] == pytest.approx(ok.ci_lo_pp.mean())


def test_cell_status_grades_candidates_on_all_three_criteria_and_others_on_bias():
    draws = world(se=0.1)  # SE ratio 0.5: every candidate's interval is too narrow
    st = cell_status(metrics_table(draws, truth_pp=TRUTH))
    assert st.loc[("A", "E8"), "status"] == "fail"  # bias passes, the SE ratio does not
    assert st.loc[("A", "E5"), "status"] == "pass"  # exploration: bias only
    for e in NOT_GRADED:
        assert st.loc[("A", e), "status"] == "not graded"
    biased = cell_status(metrics_table(world(bias={("A", "E5"): 0.5}), truth_pp=TRUTH))
    assert biased.loc[("A", "E5"), "status"] == "fail"


def test_a_value_near_its_threshold_is_borderline():
    st = cell_status(metrics_table(world(bias={("A", "E8"): 0.13, ("A", "E6"): 0.13}), truth_pp=TRUTH))
    assert st.loc[("A", "E8"), "borderline"] and st.loc[("A", "E6"), "borderline"]
    assert not st.loc[("A", "E9"), "borderline"]


def test_verdict_needs_both_a_and_b_and_ignores_c():
    st = cell_status(metrics_table(world(bias={("B", "E9"): 0.5, ("C", "E8"): 0.8}), truth_pp=TRUTH))
    assert verdict(st, "E8") == "pass"  # C is not used for selection (§6.9)
    assert verdict(st, "E9") == "fail"
    assert verdict(st, "E5") == "pass (bias only)"
    assert verdict(st, "R0") == "not graded"
    near = cell_status(metrics_table(world(bias={("B", "E10"): 0.13}), truth_pp=TRUTH))
    assert verdict(near, "E10").endswith(" *")


def test_compact_table_is_the_slide_7_version():
    compact = scoreboard_compact(world(), truth_pp=TRUTH)
    assert list(compact.columns) == ["Model", "Library", "ATE in A", "ATE in B", "ATE in C", "pass/fail"]
    lo, hi = TRUTH - Z * 0.25, TRUTH + Z * 0.25
    assert compact.loc["E9", "ATE in A"] == f"0.45 [{lo:.2f}, {hi:.2f}]"
    assert compact.loc["E5", "ATE in A"] == "0.45"
    assert compact.loc["E9", "pass/fail"] == "pass" and compact.loc["Truth", "pass/fail"] == ""


def test_goto_table_shows_mc_ses_borderline_labels_and_the_role():
    m = metrics_table(world(bias={("A", "E1"): 0.13}), truth_pp=TRUTH)
    table = goto_table(m)
    assert list(table.index) == [(e, s) for e in CANDIDATES for s in ("A", "B")]
    mcse = 0.2 / np.sqrt(50)
    assert table.loc[("E1", "A"), "Bias (pp)"] == f"0.13 ± {mcse:.2f} (borderline)"
    assert table.loc[("E8", "A"), "Bias (pp)"] == f"0.00 ± {mcse:.2f}"
    assert table.loc[("E8", "A"), "SE ratio"].startswith("1.25 ± ")
    roles = table.xs("A", level="scenario")["Go-to"]
    assert (roles == "primary").sum() == 1 and roles.loc["E8"] == "primary"  # equal scores: CANDIDATES order
    assert roles.loc["E9"] == "co-go-to"


def test_goto_table_names_the_least_bad_when_none_passes():
    bias = {(s, e): b for s in ("A", "B") for e, b in zip(CANDIDATES, (0.5, 0.4, 0.3, 0.6))}
    roles = goto_table(metrics_table(world(bias=bias), truth_pp=TRUTH)).xs("A", level="scenario")["Go-to"]
    assert roles.loc["E9"] == "least bad (none passed)" and (roles != "").sum() == 1


def test_cross_package_uses_paired_draws():
    draws = world(bias={("A", "E7"): 0.1, ("A", "E11"): -0.1})
    drop = (draws.scenario == "A") & (draws.estimator == "E11") & (draws.draw == 0)
    draws = draws[~drop]
    table = cross_package_table(draws)
    assert list(table.index) == [(s, p) for s in ("A", "B", "C") for p in ("E7 vs E11", "E9 vs E12")]
    row = table.loc[("A", "E7 vs E11")]
    assert row["draws"] == 49
    assert row["Difference (pp)"] == "0.20" and row["Mean |draw difference| (pp)"] == "0.20"
    e7 = draws[(draws.scenario == "A") & (draws.estimator == "E7") & (draws.draw > 0)].estimate_pp.mean()
    assert row["EconML mean (pp)"] == f"{e7:.2f}"


def test_bias_removed_check_reads_e2_against_90_percent():
    def check(e2_bias):
        draws = world(bias={("A", "E2"): e2_bias, ("B", "E2"): -e2_bias})
        return bias_removed_check(metrics_table(draws, truth_pp=TRUTH))

    ok = check(0.1)  # 90% removed in both
    assert ok.pct_bias_removed.round(6).tolist() == [90.0, 90.0]
    assert ok.mcse_pct.iloc[0] == pytest.approx(100 * 0.2 / np.sqrt(50) / 1.0)
    assert ok.verdict.tolist() == ["consistent", "consistent"]
    assert check(0.3).verdict.tolist() == ["below", "below"]  # 70% ± 2.8
    assert check(0.0).verdict.tolist() == ["above", "above"]  # 100% ± 2.8
    draws = world()
    na = bias_removed_check(metrics_table(draws[draws.estimator != "E2"], truth_pp=TRUTH))
    assert na.verdict.tolist() == ["n/a", "n/a"]


def test_scoreboard_keys_are_lowercase_and_match_the_tables():
    keys = {k: (v, u) for k, v, u in scoreboard_keys(world(bias={("A", "E2"): 0.1}), truth_pp=TRUTH)}
    assert keys["ate_a_e5d_pp"] == (pytest.approx(TRUTH), "pp")
    assert keys["ate_cproxy_e10_pp"][0] == pytest.approx(TRUTH)
    assert keys["ci_lo_b_e9_pp"][0] == pytest.approx(TRUTH - Z * 0.25)
    assert keys["pct_bias_removed_a_e2_pct"] == (pytest.approx(90.0), "pct")
    assert "ci_lo_a_e5_pp" not in keys and "ate_cproxy_e5_pp" not in keys
    assert all(k == k.lower() for k in keys)


def test_a_candidate_is_borderline_on_its_se_ratio_alone():
    st = cell_status(metrics_table(world(se=0.31), truth_pp=TRUTH))  # SE ratio 1.55 ± 0.16, near 1.6; bias 0
    m = metrics_table(world(se=0.31), truth_pp=TRUTH).loc[("A", "E8")]
    assert not m.borderline_bias and m.borderline_seratio
    assert st.loc[("A", "E8"), "borderline"]


def test_the_claim_band_is_two_mc_ses_and_works_with_a_negative_naive_bias():
    draws = world(bias={("A", "E2"): 0.15, ("B", "E2"): 0.1, ("B", "R0"): -1.0})
    claim = bias_removed_check(metrics_table(draws, truth_pp=TRUTH))
    assert claim.loc["A", "pct_bias_removed"] == pytest.approx(85.0)  # 85% ± 2.8: within 2 MC SEs, not 1
    assert claim.loc["A", "verdict"] == "consistent"
    assert claim.loc["B", "mcse_pct"] > 0 and claim.loc["B", "verdict"] == "consistent"  # naive bias -1.0


def test_no_negative_zero_and_c_proxy_only_for_candidates():
    draws = pd.concat([world(bias={("B", "E7"): -0.001}), rows("Cproxy", "E5", TRUTH)], ignore_index=True)
    assert cross_package_table(draws).loc[("B", "E7 vs E11"), "Difference (pp)"] == "0.00"
    assert scoreboard_table(draws, truth_pp=TRUTH).loc["E5", "C-proxy ATE"] == ""
