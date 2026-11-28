"""The OSRCT sampler, its scenarios and the committed draw cache (spec §6.1 to §6.4, §12.8; ticket C1)."""
import numpy as np
import pandas as pd
import pytest

from answerkey.toolkit import (N_CC, N_DRAWS, OSRCT_DRAWS, RESULTS_DIR, SCENARIOS, SEED, build_osrct_draws,
                               complete_cases, load_data, load_draw, osrct_keep, production_child,
                               targeting_p, targeting_score)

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


def test_z_uses_the_sample_sd(cc):
    s = np.log1p(cc.mrm2)
    np.testing.assert_allclose(targeting_score(cc, "C"), -1.5 * (s - s.mean()) / s.std(ddof=1))


def test_targeting_p_refuses_rows_other_than_the_complete_cases(cc):
    with pytest.raises(ValueError):
        targeting_p(cc.iloc[:1000], "A")


def test_osrct_keep_follows_section_6_4_exactly(cc):
    p, t = targeting_p(cc, "A"), cc.treatment.to_numpy()
    child = np.random.SeedSequence(SEED).spawn(160)[7]
    u = np.random.default_rng(child).random(48_899)
    keep, draw_seed = osrct_keep(p, t, 7)
    np.testing.assert_array_equal(keep, np.where(t == 1, u < p / 2, u < 1 - p))
    assert draw_seed == int(child.generate_state(1)[0] % 2**31)
    assert 0 <= draw_seed < 2**31
    assert osrct_keep(p, t, 7)[1] == draw_seed  # deterministic


def test_cache_has_the_section_12_8_keys_dtypes_and_shapes(cache):
    assert sorted(cache) == ["draw_seed", "keep_A", "keep_B", "keep_C", "p_A", "p_B", "p_C"]
    assert cache["draw_seed"].dtype == np.uint32 and cache["draw_seed"].shape == (3, N_DRAWS)
    for s in SCENARIOS:
        assert cache[f"p_{s}"].dtype == np.float64 and cache[f"p_{s}"].shape == (N_CC,)
        assert cache[f"keep_{s}"].dtype == np.bool_ and cache[f"keep_{s}"].shape == (N_DRAWS, N_CC)


def test_cache_equals_a_fresh_recomputation(df, cache):
    fresh = build_osrct_draws(df)
    for k, v in fresh.items():
        np.testing.assert_array_equal(cache[k], v, err_msg=k)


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
        se = np.sqrt(N_DRAWS * (pi[m] * (1 - pi[m])).sum()) / (N_DRAWS * n)
        assert abs(k.mean() - expected) <= 4 * se, (scenario, b, k.mean(), expected, se)
        # Kept treated share: ratio estimator, delta-method SE.
        r = (pi[m] * t[m]).sum() / pi[m].sum()
        share = k[:, t[m] == 1].sum() / k.sum()
        se_r = np.sqrt(N_DRAWS * ((t[m] - r) ** 2 * pi[m] * (1 - pi[m])).sum()) / (N_DRAWS * pi[m].sum())
        assert abs(share - r) <= 4 * se_r, (scenario, b, share, r, se_r)
