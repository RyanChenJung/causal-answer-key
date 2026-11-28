"""The OSRCT sampler, its scenarios and the committed draw cache (spec §6.1 to §6.4, §12.8; ticket C1)."""
import numpy as np
import pandas as pd
import pytest

from answerkey import toolkit
from answerkey.toolkit import (ADJUSTMENT_SETS, FEATURES, OSRCT_DRAWS, RESULTS_DIR, SCENARIOS, build_osrct_draws,
                               complete_cases, load_data, load_draw, osrct_keep, production_child, targeting_p,
                               targeting_score, write_osrct_draws)

# Spec §6.3: score SD, true p range and share outside [0.05, 0.95], at the spec's displayed precision.
SECTION_6_3 = {
    "A": dict(sd=2.01, p_min=0.000, p_max=1.000, range_decimals=3, outside_pct=14.7),
    "B": dict(sd=1.00, p_min=0.29, p_max=0.88, range_decimals=2, outside_pct=0.0),
    "C": dict(sd=1.50, p_min=0.009, p_max=0.976, range_decimals=3, outside_pct=2.1),
}


@pytest.fixture(scope="module")
def df():
    return load_data(verbose=False)


@pytest.fixture(scope="module")
def cc(df):
    return complete_cases(df)


@pytest.fixture(scope="module")
def cache():
    with np.load(RESULTS_DIR / OSRCT_DRAWS) as f:
        return {k: f[k] for k in f.files}


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_targeting_p_matches_the_section_6_3_tables(cc, scenario):
    want = SECTION_6_3[scenario]
    score, p = targeting_score(cc, scenario), targeting_p(cc, scenario)
    np.testing.assert_allclose(p, 1 / (1 + np.exp(-score)))
    assert round(score.std(ddof=1), 2) == want["sd"]
    assert round(p.min(), want["range_decimals"]) == want["p_min"]
    assert round(p.max(), want["range_decimals"]) == want["p_max"]
    assert round(100 * ((p < 0.05) | (p > 0.95)).mean(), 1) == want["outside_pct"]


def test_scenario_b_has_six_distinct_p_values(cc):
    assert len(np.unique(targeting_p(cc, "B"))) == 6


def test_targeting_scores_match_the_section_6_3_formulas(cc):
    """The §6.3 formulas transcribed literally, in float64, with z() = sample-SD standardization."""
    hpa, freq, years, mrm2, dormant = (cc[c].to_numpy(dtype=float) for c in ("hpa", "freq", "years", "mrm2", "dormant"))
    z = lambda s: (s - s.mean()) / s.std(ddof=1)
    expected = {
        "A": z(np.log1p(freq)) - z(mrm2) + z(np.log1p(hpa)),
        "B": z(1.5 * ((mrm2 <= 6) & (freq >= 5)) - 1.0 * (dormant == 1) + 0.8 * ((hpa > 50) & (years > 5))),
        "C": -1.5 * z(np.log1p(mrm2)),
    }
    for s, e in expected.items():
        np.testing.assert_allclose(targeting_score(cc, s), e, rtol=1e-12, atol=1e-12, err_msg=s)


def test_adjustment_sets_follow_section_6_2():
    assert ADJUSTMENT_SETS["A"] == ADJUSTMENT_SETS["B"] == ADJUSTMENT_SETS["RCT"] == FEATURES
    assert set(FEATURES) - set(ADJUSTMENT_SETS["C"]) == {"mrm2", "dormant"} and len(ADJUSTMENT_SETS["C"]) == 6
    assert set(FEATURES) - set(ADJUSTMENT_SETS["Cproxy"]) == {"mrm2"} and len(ADJUSTMENT_SETS["Cproxy"]) == 7


def test_targeting_p_refuses_rows_other_than_the_complete_cases(cc):
    with pytest.raises(ValueError):
        targeting_p(cc.iloc[:1000], "A")


def test_osrct_keep_follows_section_6_4_exactly(cc):
    p, t = targeting_p(cc, "A"), cc.treatment.to_numpy()
    child = np.random.SeedSequence(20261208).spawn(160)[7]
    u = np.random.default_rng(child).random(48_899)
    keep, draw_seed = osrct_keep(p, t, 7)
    np.testing.assert_array_equal(keep, np.where(t == 1, u < p / 2, u < 1 - p))
    assert draw_seed == int(child.generate_state(1)[0] % 2**31)
    assert 0 <= draw_seed < 2**31
    assert osrct_keep(p, t, 7)[1] == draw_seed  # deterministic


def test_cache_has_the_section_12_8_keys_dtypes_and_shapes(cache):
    assert sorted(cache) == ["draw_seed", "keep_A", "keep_B", "keep_C", "p_A", "p_B", "p_C"]
    assert cache["draw_seed"].dtype == np.uint32 and cache["draw_seed"].shape == (3, 50)
    for s in SCENARIOS:
        assert cache[f"p_{s}"].dtype == np.float64 and cache[f"p_{s}"].shape == (48_899,)
        assert cache[f"keep_{s}"].dtype == np.bool_ and cache[f"keep_{s}"].shape == (50, 48_899)


def test_draw_seeds_follow_the_section_6_4_literals(cache):
    children = np.random.SeedSequence(20261208).spawn(160)
    expected = [[int(children[i * 50 + d].generate_state(1)[0] % 2**31) for d in range(50)] for i in range(3)]
    np.testing.assert_array_equal(cache["draw_seed"], expected)
    assert [production_child(s, 49) for s in "ABC"] == [49, 99, 149]


def test_cache_equals_a_fresh_recomputation(df, cache):
    """Masks and seeds must match exactly. p may differ in the last bit across machines, because
    exp and log1p come from each platform's math library (spec §12.5), so it gets a tight tolerance."""
    fresh = build_osrct_draws(df)
    for k, v in fresh.items():
        if k.startswith("p_"):
            np.testing.assert_allclose(cache[k], v, rtol=1e-12, atol=0, err_msg=k)
        else:
            np.testing.assert_array_equal(cache[k], v, err_msg=k)


def test_no_keep_decision_sits_within_1e_9_of_its_threshold(cc, cache):
    """The margin that makes the masks machine-independent: a last-bit change in p cannot flip one."""
    children = np.random.SeedSequence(20261208).spawn(160)
    t = cc.treatment.to_numpy() == 1
    for i, s in enumerate(SCENARIOS):
        p = cache[f"p_{s}"]
        threshold = np.where(t, p / 2, 1 - p)
        for d in range(50):
            u = np.random.default_rng(children[i * 50 + d]).random(48_899)
            assert np.abs(u - threshold).min() > 1e-9, (s, d)


def test_write_osrct_draws_goes_under_results_dev_in_dev_mode(df, tmp_path, monkeypatch):
    monkeypatch.setattr(toolkit, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(toolkit, "RUN_MODE", "dev")
    path = write_osrct_draws(df)
    assert path == tmp_path / "dev" / OSRCT_DRAWS
    fresh = build_osrct_draws(df)
    with np.load(path) as f:
        assert sorted(f.files) == sorted(fresh)
        for k, v in fresh.items():
            np.testing.assert_array_equal(f[k], v, err_msg=k)


def test_load_draw_returns_the_cached_draw_and_cproxy_reuses_c(df, cache):
    rows, p, seed = load_draw(df, "B", 3)
    keep = cache["keep_B"][3]
    assert len(rows) == keep.sum() and rows.index.equals(pd.RangeIndex(len(rows)))
    assert {"log_hpa", "log_freq"} <= set(rows.columns)
    np.testing.assert_array_equal(p, cache["p_B"][keep])
    assert seed == cache["draw_seed"][1, 3] == osrct_keep(cache["p_B"], complete_cases(df).treatment,
                                                          production_child("B", 3))[1]
    rows_c, p_c, seed_c = load_draw(df, "C", 11)
    rows_x, p_x, seed_x = load_draw(df, "Cproxy", 11)
    assert rows_x.equals(rows_c) and seed_x == seed_c
    np.testing.assert_array_equal(p_x, p_c)
    for bad in (-1, 50):
        with pytest.raises(ValueError):
            load_draw(df, "A", bad)


def _bins(p):
    """Deciles of the true p, or its distinct values when there are fewer than 10 (spec §6.1)."""
    values = np.unique(p)
    if len(values) < 10:
        return np.searchsorted(values, p)
    return pd.qcut(p, 10, labels=False)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_kept_fraction_and_treated_share_match_exact_expectations_per_bin(cc, cache, scenario):
    """Spec §6.1, pooled over the 50 production draws, with a 4 × binomial MC SE tolerance."""
    p, t = cache[f"p_{scenario}"], cc.treatment.to_numpy()
    keep = cache[f"keep_{scenario}"]
    pi = np.where(t == 1, p / 2, 1 - p)  # each person's keep probability
    bins = _bins(p)
    assert len(np.unique(bins)) == (6 if scenario == "B" else 10)
    for b in np.unique(bins):
        m = bins == b
        n, k = m.sum(), keep[:, m]
        # Kept fraction: sum over 50 draws of independent Bernoulli(pi) per person.
        expected = pi[m].mean()
        se = np.sqrt(50 * (pi[m] * (1 - pi[m])).sum()) / (50 * n)
        assert abs(k.mean() - expected) <= 4 * se, (scenario, b, k.mean(), expected, se)
        # Kept treated share: ratio estimator, delta-method SE.
        r = (pi[m] * t[m]).sum() / pi[m].sum()
        share = k[:, t[m] == 1].sum() / k.sum()
        se_r = np.sqrt(50 * ((t[m] - r) ** 2 * pi[m] * (1 - pi[m])).sum()) / (50 * pi[m].sum())
        assert abs(share - r) <= 4 * se_r, (scenario, b, share, r, se_r)
