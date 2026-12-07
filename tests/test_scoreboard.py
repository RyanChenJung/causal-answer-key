"""The §6.13 scoreboard tables, the cross-package table and the ~90% check (ticket D4a), on toy draws."""
import numpy as np
import pandas as pd
import pytest

from answerkey.toolkit import (BREAKDOWN, CANDIDATES, ESTIMATOR_IDS, METHODS, bias_removed_check, cell_status,
                               cproxy_bias_removed, cross_package_table, failure_annotations, failure_keys,
                               failure_summary, goto, goto_table, mean_ci, metrics_keys, metrics_table,
                               scoreboard_compact, scoreboard_keys, scoreboard_table, verdict)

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
    for e in ("R0", "R1", "R2", "E5d"):  # literal IDs, not the imported constant
        assert st.loc[("A", e), "status"] == "not graded"
    assert verdict(st, "E5d") == "not graded"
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


def fmt(x, nd=2):
    return f"{round(x, nd) + 0.0:.{nd}f}"


def shift_ci(draws, scenario, est, n_draws, by=5.0):
    """Moves the CIs of the first n draws of one cell by `by` pp, so they miss the truth; estimates and SEs stay."""
    hit = (draws.scenario == scenario) & (draws.estimator == est) & (draws.draw < n_draws)
    draws.loc[hit, ["ci_lo_pp", "ci_hi_pp"]] += by
    return draws


def test_a_decisive_fail_is_not_borderline_even_with_a_borderline_value():
    draws = world(bias={("A", "E1"): 0.6}, se=0.2)  # bias 0.6 ± 0.03: fails by ~16 MC SEs; SE ratio 1.00 ± 0.10
    m = metrics_table(draws, truth_pp=TRUTH)
    assert not m.loc[("A", "E1"), "borderline_bias"] and m.loc[("A", "E1"), "borderline_seratio"]
    st = cell_status(m)
    assert st.loc[("A", "E1"), "status"] == "fail" and not st.loc[("A", "E1"), "borderline"]
    assert verdict(st, "E1") == "fail"


def test_a_fail_whose_every_failing_value_is_borderline_is_marked():
    st = cell_status(metrics_table(world(bias={("A", "E1"): 0.14}), truth_pp=TRUTH))  # 0.14 ± 0.028 vs 0.13
    assert st.loc[("A", "E1"), "status"] == "fail" and st.loc[("A", "E1"), "borderline"]
    assert verdict(st, "E1") == "fail *"
    both = cell_status(metrics_table(world(bias={("A", "E1"): 0.14, ("B", "E1"): 0.6}), truth_pp=TRUTH))
    assert verdict(both, "E1") == "fail"  # B fails decisively, so the verdict cannot flip


def test_a_candidate_is_borderline_on_its_coverage_alone():
    draws = shift_ci(world(), "A", "E8", 4)
    m = metrics_table(draws, truth_pp=TRUTH).loc[("A", "E8")]
    assert m.coverage_pct == pytest.approx(90.0) and m.mcse_cov_pct == pytest.approx(100 * np.sqrt(0.09 / 50))
    assert m.borderline_cov and not m.borderline_bias and not m.borderline_seratio
    st = cell_status(metrics_table(draws, truth_pp=TRUTH))
    assert st.loc[("A", "E8"), "status"] == "pass" and st.loc[("A", "E8"), "borderline"]
    assert verdict(st, "E8") == "pass *"


def test_every_scenario_column_reads_its_own_scenario():
    bias = {("A", "E8"): 0.1, ("B", "E8"): -0.2, ("C", "E8"): 0.3, ("Cproxy", "E8"): 0.5,
            ("A", "E6"): 0.05, ("B", "E6"): -0.15, ("C", "E6"): 0.25}
    draws = world(bias=bias)
    full, compact = scoreboard_table(draws, truth_pp=TRUTH), scoreboard_compact(draws, truth_pp=TRUTH)
    for s, b in (("A", 0.1), ("B", -0.2), ("C", 0.3)):
        lo, hi = fmt(TRUTH + b - Z * 0.25), fmt(TRUTH + b + Z * 0.25)
        assert full.loc["E8", f"{s} ATE"] == fmt(TRUTH + b)
        assert full.loc["E8", f"{s} 95% CI"] == f"[{lo}, {hi}]"
        assert compact.loc["E8", f"ATE in {s}"] == f"{fmt(TRUTH + b)} [{lo}, {hi}]"
    for s, b in (("A", 0.05), ("B", -0.15), ("C", 0.25)):
        assert full.loc["E6", f"{s} ATE"] == compact.loc["E6", f"ATE in {s}"] == fmt(TRUTH + b)
        assert full.loc["E6", f"{s} % bias removed"] == fmt(100 * (1 - abs(b)), 1)
    assert full.loc["E8", "C-proxy ATE"] == fmt(TRUTH + 0.5)  # C-proxy, not C's 0.75


def test_scoreboard_keys_hold_both_bounds_for_every_candidate_and_scenario():
    bias = {(s, e): 0.01 * (i + 1) * (j + 1) for i, s in enumerate(("A", "B", "C", "Cproxy"))
            for j, e in enumerate(CANDIDATES)}
    draws = world(bias=bias)
    keys = {k: v for k, v, _ in scoreboard_keys(draws, truth_pp=TRUTH)}
    ci = mean_ci(draws)
    assert len(ci) == 16
    for (s, e), (lo, hi) in ci.iterrows():
        assert keys[f"ci_lo_{s.lower()}_{e.lower()}_pp"] == pytest.approx(lo)
        assert keys[f"ci_hi_{s.lower()}_{e.lower()}_pp"] == pytest.approx(hi)
        assert hi - lo == pytest.approx(2 * Z * 0.25) and (lo + hi) / 2 == pytest.approx(TRUTH + bias[(s, e)])


def test_every_bias_removed_cell_of_the_full_table_has_a_key():
    draws = world(bias={("A", "E2"): 0.1, ("B", "E2"): -0.2, ("C", "E8"): 0.3})
    m = metrics_table(draws, truth_pp=TRUTH)
    full = scoreboard_table(draws, truth_pp=TRUTH)
    keys = {k: v for k, v, _ in metrics_keys(m, goto(m))}  # C10 writes them; scoreboard_keys must not repeat them
    assert not any(k.startswith("pct_") for k, _, _ in scoreboard_keys(draws, truth_pp=TRUTH))
    for s in ("A", "B", "C"):
        for e in full.index.drop("Truth"):
            if cell := full.loc[e, f"{s} % bias removed"]:
                assert fmt(keys[f"pct_bias_removed_{s.lower()}_{e.lower()}_pct"], 1) == cell
    assert keys["pct_bias_removed_a_e2_pct"] == pytest.approx(90.0)
    assert keys["pct_bias_removed_b_e2_pct"] == pytest.approx(80.0)


def test_goto_table_fills_every_column_from_its_own_scenario():
    bias = {("A", "E8"): 0.05, ("B", "E8"): -0.08, ("A", "E9"): -0.003, ("B", "E9"): 0.02}
    draws = shift_ci(world(bias=bias), "A", "E10", 10)  # E10 fails in A on coverage alone (80%)
    m = metrics_table(draws, truth_pp=TRUTH)
    table = goto_table(m)
    scores = goto(m)["scores"]
    for e in CANDIDATES:
        for s in ("A", "B"):
            r, row = m.loc[(s, e)], table.loc[(e, s)]
            assert row["Model"] == METHODS[e][0]
            assert row["Bias (pp)"].startswith(f"{fmt(r.bias_pp)} ± {fmt(r.mcse_bias_pp)}")
            assert row["RMSE (pp)"] == fmt(r.rmse_pp)
            assert row["Coverage (%)"].startswith(f"{fmt(r.coverage_pct, 1)} ± {fmt(r.mcse_cov_pct, 1)}")
            assert row["SE ratio"].startswith(f"{fmt(r.se_ratio)} ± {fmt(r.mcse_seratio)}")
            assert row["Pass"] == ("pass" if r.pass_all else "fail")
            assert row["Score (pp)"] == fmt(scores[e])
    assert table.loc[("E9", "A"), "Bias (pp)"].startswith("0.00 ± ")  # -0.003: no "-0.00"
    assert table.loc[("E10", "A"), "Pass"] == "fail" and m.loc[("A", "E10"), "pass_bias"]
    assert table.loc[("E10", "B"), "Pass"] == "pass"
    assert table.loc[("E8", "A"), "SE ratio"] != table.loc[("E8", "A"), "Bias (pp)"]
    assert scores["E8"] != scores["E9"]


def test_cross_package_mean_absolute_difference_is_not_the_gap_of_the_means():
    draws = world()
    hit = (draws.scenario == "A") & (draws.estimator == "E11")
    draws.loc[hit, "estimate_pp"] += np.where(draws.loc[hit, "draw"] % 2 == 0, 0.1, -0.1)
    row = cross_package_table(draws).loc[("A", "E7 vs E11")]
    assert row["Difference (pp)"] == "0.00" and row["Mean |draw difference| (pp)"] == "0.10"


def test_the_rct_unit_writes_no_ci_or_scoreboard_key():
    draws = pd.concat([world(), *(rows("RCT", e, TRUTH, se=0.25 if e in CANDIDATES else None, n=1)
                                  for e in ESTIMATOR_IDS)], ignore_index=True)
    assert "RCT" not in mean_ci(draws).index.get_level_values("scenario")
    assert not any("_rct_" in k for k, _, _ in scoreboard_keys(draws, truth_pp=TRUTH))


def test_methods_name_library_and_family_follow_6_5():
    library = {"R0": "numpy", "R1": "numpy", **{e: "DoWhy" for e in ("R2", "E1", "E2", "E3", "E4")},
               **{e: "EconML" for e in ("E5", "E5d", "E6", "E7", "E8", "E9", "E10")}, "E11": "CausalML",
               "E12": "CausalML"}
    family = {"R0": "Reference", "R1": "Reference", "R2": "Reference", "E1": "Regression",
              **{e: "Propensity score" for e in ("E2", "E3", "E4")},
              **{e: "Meta-learners" for e in ("E5", "E5d", "E6", "E7", "E11")},
              **{e: "Doubly robust and DML" for e in ("E8", "E9", "E10", "E12")}}
    assert set(METHODS) == set(ESTIMATOR_IDS)
    assert {e: v[1] for e, v in METHODS.items()} == library
    assert {e: v[2] for e, v in METHODS.items()} == family
    assert METHODS["E9"][0] == "EconML-R-LGBM-L (LinearDML)" and METHODS["E2"][0] == "DoWhy-PS-Strat-LR"


GRADED = [e for e in ESTIMATOR_IDS if e not in ("R0", "R1", "R2", "E5d")]


def test_failure_annotations_list_every_failing_graded_cell_with_its_breakdown_item():
    bias = {("C", e): 0.6 for e in ESTIMATOR_IDS if e != "R0"} | {("Cproxy", e): 0.3 for e in CANDIDATES}
    table = failure_annotations(metrics_table(world(bias=bias), truth_pp=TRUTH))
    assert list(table.index) == [("C", e) for e in GRADED] + [("Cproxy", e) for e in CANDIDATES]
    assert table.loc[("C", "E5"), "What failed"] == "bias +0.60 pp"  # exploration: bias only
    assert table.loc[("C", "E9"), "What failed"].startswith("bias +0.60 pp; coverage ")
    assert table.loc[("C", "E9"), "Model"] == "EconML-R-LGBM-L (LinearDML)"
    assert set(table.xs("C").iloc[:, -1]) == {BREAKDOWN["C"]} and "unmeasured confounding" in BREAKDOWN["C"]
    assert set(table.xs("Cproxy").iloc[:, -1]) == {BREAKDOWN["Cproxy"]}


def test_failure_annotations_name_coverage_and_se_ratio_failures():
    cov = failure_annotations(metrics_table(shift_ci(world(), "A", "E8", 15), truth_pp=TRUTH))
    assert list(cov.index) == [("A", "E8")]
    assert cov.loc[("A", "E8"), "What failed"] == "coverage 70%"
    assert "positivity" in cov.loc[("A", "E8"), "Week 7 breakdown item"]
    narrow = failure_annotations(metrics_table(world(se=0.1), truth_pp=TRUTH))  # SE ratio 0.50 everywhere
    assert narrow.loc[("B", "E1"), "What failed"] == "coverage 66%; SE ratio 0.50"
    assert "misspecification" in narrow.loc[("B", "E1"), "Week 7 breakdown item"]
    assert failure_annotations(metrics_table(world(), truth_pp=TRUTH)).empty


def test_failure_summary_is_written_from_the_cells():
    bias = {("C", e): 0.6 for e in ESTIMATOR_IDS if e != "R0"} | {("C", "E9"): 0.8, ("A", "E2"): 0.1}
    bias |= {("Cproxy", e): 0.3 for e in CANDIDATES} | {("Cproxy", "E9"): 0.2}
    a, b, c, cproxy = failure_summary(metrics_table(world(bias=bias), truth_pp=TRUTH))
    # E2's 0.10 pp is within 2 MC SEs (2 × 0.028) of the 0.13 band, so it is borderline
    assert a == ("A (positivity): all 12 graded methods pass; the largest |bias| is 0.10 pp (E2, borderline), "
                 "inside the ±0.13 pp band.")
    assert b == ("B (model misspecification): all 12 graded methods pass; the largest |bias| is 0.00 pp (E1), "
                 "inside the ±0.13 pp band.")
    assert c == ("C (unmeasured confounding): 12 of 12 graded methods fail, all on bias, from +0.60 pp (E1) to "
                 "+0.80 pp (E9); the 4 candidates' 95% CIs cover the truth in 8% to 26% of draws.")
    assert cproxy == ("C-proxy (unmeasured confounding): 4 of 4 graded methods fail, all on bias, from +0.20 pp (E9) "
                      "to +0.30 pp (E1); their 95% CIs cover the truth in 86% to 94% of draws. Keeping `dormant` "
                      "removes 50% to 75% of C's bias, not all of it.")  # E1: 0.3 of 0.6 left; E9: 0.2 of 0.8


def test_failure_summary_says_when_a_failure_is_not_on_bias():
    a = failure_summary(metrics_table(shift_ci(world(), "A", "E8", 15), truth_pp=TRUTH))[0]
    assert a.startswith("A (positivity): 1 of 12 graded methods fail, 0 of them on bias")
    assert a.endswith("in 70% to 70% of draws.")


def test_a_fail_with_one_decisive_and_one_borderline_failing_criterion_is_not_borderline():
    m = metrics_table(world(bias={("A", "E1"): 0.6}, se=0.176), truth_pp=TRUTH)  # SE ratio 0.88 ± 0.09 vs 0.9
    e1 = m.loc[("A", "E1")]
    assert not e1.pass_bias and not e1.borderline_bias and not e1.pass_seratio and e1.borderline_seratio
    st = cell_status(m)
    assert st.loc[("A", "E1"), "status"] == "fail" and not st.loc[("A", "E1"), "borderline"]


def test_a_borderline_fail_is_marked_in_the_annotations_and_the_summary():
    bias = {("C", e): 0.6 for e in CANDIDATES} | {("Cproxy", e): 0.3 for e in CANDIDATES} | {("Cproxy", "E9"): 0.14}
    m = metrics_table(world(bias=bias), truth_pp=TRUTH)  # C-proxy E9: 0.14 ± 0.028 against the 0.13 band
    table = failure_annotations(m)
    assert table.loc[("Cproxy", "E9"), "What failed"] == "bias +0.14 pp (borderline)"
    assert table.loc[("Cproxy", "E1"), "What failed"] == "bias +0.30 pp; coverage 86%"
    cproxy = failure_summary(m)[-1]
    assert cproxy.startswith("C-proxy (unmeasured confounding): 4 of 4 graded methods fail (E9 borderline), all on bias")


def test_the_share_of_c_bias_removed_is_keyed_per_estimator_and_only_where_c_fails_on_bias():
    bias = {("C", e): 0.6 for e in CANDIDATES} | {("C", "E9"): 0.8, ("C", "E10"): 0.05}
    bias |= {("Cproxy", e): 0.3 for e in CANDIDATES} | {("Cproxy", "E9"): 0.2}
    m = metrics_table(world(bias=bias), truth_pp=TRUTH)
    assert cproxy_bias_removed(m).round(6).to_dict() == {"E1": 50.0, "E8": 50.0, "E9": 75.0}  # E10 passes in C
    keys = {k: (round(v, 6), u) for k, v, u in failure_keys(m)}
    assert keys == {"pct_c_bias_removed_cproxy_e1_pct": (50.0, "pct"), "pct_c_bias_removed_cproxy_e8_pct": (50.0, "pct"),
                    "pct_c_bias_removed_cproxy_e9_pct": (75.0, "pct")}
    assert failure_keys(metrics_table(world(), truth_pp=TRUTH)) == []
