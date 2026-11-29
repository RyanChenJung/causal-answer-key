"""Power functions (spec §4.4; ticket A4): the hand formula, its inverse, the cell form and the pilot table."""
import numpy as np
import pytest
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from answerkey.toolkit import complete_cases, load_data, mde_pp, n_per_arm

Z = 1.959963984540054 + 0.8416212335729143  # z_{0.975} + z_{0.80}


@pytest.fixture(scope="module")
def df():
    return load_data(verbose=False)


@pytest.fixture(scope="module")
def inputs(df):
    """§4.4 inputs: the 1:1 arm's rate, the average ratio-arm size, and the four red/blue x arm cells."""
    treated = df[df.treatment == 1]
    cells = complete_cases(df).groupby(["red0", "treatment"]).gave.agg(rate="mean", n="size")
    return treated.loc[treated.ratio == 1, "gave"].mean(), len(treated) / 3, cells


def test_mde_is_the_hand_formula():
    p, n = 0.02075, 11_132
    assert mde_pp(p, n) == pytest.approx(100 * Z * np.sqrt(2 * p * (1 - p) / n), rel=1e-12)
    assert mde_pp(p, n, power=0.5) == pytest.approx(100 * 1.959963984540054 * np.sqrt(2 * p * (1 - p) / n), rel=1e-12)
    assert mde_pp(p, n, alpha=0.10) < mde_pp(p, n)


def test_scalar_inputs_mean_two_equal_arms_and_sequences_mean_cells():
    assert mde_pp(0.02, 10_000) == pytest.approx(mde_pp([0.02, 0.02], [10_000, 10_000]), rel=1e-15)
    rates, sizes = np.array([0.020, 0.021, 0.014, 0.024]), np.array([9817, 19322, 6500, 13260])
    assert mde_pp(rates, sizes) == pytest.approx(100 * Z * np.sqrt(np.sum(rates * (1 - rates) / sizes)), rel=1e-12)
    assert mde_pp([0.02, 0.03], 5000) == pytest.approx(100 * Z * np.sqrt((0.02 * 0.98 + 0.03 * 0.97) / 5000),
                                                       rel=1e-12)


@pytest.mark.parametrize("p, effect", [(0.02075, 0.19), (0.02, 0.5), ([0.02, 0.021, 0.014, 0.024], 0.74)])
def test_n_per_arm_is_the_smallest_n_that_reaches_the_effect(p, effect):
    n = n_per_arm(p, effect)
    assert isinstance(n, int)
    assert mde_pp(p, n) <= effect < mde_pp(p, n - 1)


def test_reproduces_the_section_4_4_pilot_table(inputs):
    p_1to1, n_arm, cells = inputs
    assert round(100 * p_1to1, 3) == 2.075 and n_arm == 11_132
    assert round(mde_pp(p_1to1, n_arm), 2) == 0.54
    n = n_per_arm(p_1to1, 0.19)
    assert round(n, -3) == 88_000 and round(n / n_arm, 1) == 7.9
    assert round(mde_pp(cells.rate, cells.n), 2) == 0.74


def test_normalindpower_cross_check_is_slightly_larger_as_the_spec_expects(inputs):
    """Spec §4.4: Cohen's h gives about 0.03 pp more (0.57 pp; n about 92,000)."""
    p_1to1, n_arm, _ = inputs
    h = NormalIndPower().solve_power(nobs1=n_arm, alpha=0.05, power=0.80, ratio=1)
    cohen_mde = 100 * (np.sin(np.arcsin(np.sqrt(p_1to1)) + h / 2) ** 2 - p_1to1)
    assert round(cohen_mde, 2) == 0.57 and 0.02 < cohen_mde - mde_pp(p_1to1, n_arm) < 0.05
    cohen_n = NormalIndPower().solve_power(effect_size=proportion_effectsize(p_1to1 + 0.0019, p_1to1),
                                           alpha=0.05, power=0.80, ratio=1)
    assert round(cohen_n, -3) == 92_000 and cohen_n > n_per_arm(p_1to1, 0.19)


@pytest.mark.parametrize("alpha, power", [(0.10, 0.80), (0.05, 0.90)])
def test_n_per_arm_honours_alpha_and_power(alpha, power):
    p, effect = 0.02075, 0.19
    n = n_per_arm(p, effect, alpha=alpha, power=power)
    assert n != n_per_arm(p, effect)
    assert mde_pp(p, n, alpha=alpha, power=power) <= effect < mde_pp(p, n - 1, alpha=alpha, power=power)
