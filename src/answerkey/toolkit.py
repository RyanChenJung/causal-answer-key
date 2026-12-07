# %% [markdown]
# # Shared toolkit
#
# This section holds the code that several later sections share: constants, data loading, the OSRCT
# sampler, the estimators and the scoring functions. Later sections call these functions by name.
# Read it as a reference and come back to it when a section uses one of the names below.
# The project spec is `docs/spec.md`; ticket keys such as `[C1]` name the GitHub issue that owns a block.

# %%
import hashlib
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# DoWhy, EconML and CausalML import tqdm.auto, which warns inside Jupyter when ipywidgets is missing.
# Silence that one message so the HTML stays free of warnings (spec §12.4).
warnings.filterwarnings("ignore", message="IProgress not found")

__all__ = [
    "DATA_FILE", "DATA_SHA256", "CORE_COVARIATES", "FEATURES", "SEED", "FROZEN",
    "TRUTH_PP_EXPECTED", "TRUTH_SE_PP_EXPECTED", "TIE_BAND_PP",
    "find_data_file", "load_data", "complete_cases", "with_features", "difference_in_means_pp",
]

# %% [markdown]
# **Constants** (spec §3, §6.2, §6.6). `FROZEN` holds the LightGBM settings shared by every
# estimator; add `random_state=<seed>` at each call, for example `LGBMRegressor(**FROZEN, random_state=s)`.

# %%
DATA_FILE = "data/karlan_list_2007.dta"
DATA_SHA256 = "7d13b9c4394c567a663c9eed27e1212204b65fe284f64edc772d7f61bdb330b5"

CORE_COVARIATES = ["hpa", "freq", "years", "mrm2", "dormant", "female", "couple", "red0"]
FEATURES = ["log_hpa", "log_freq", "years", "mrm2", "dormant", "female", "couple", "red0"]

SEED = 20261208
FROZEN = dict(
    n_estimators=150,
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=100,
    subsample=1.0,
    colsample_bytree=1.0,
    verbose=-1,
    n_jobs=1,
)

# Pre-registered answer key (spec §3). The truth is recomputed below and checked against these.
TRUTH_PP_EXPECTED = 0.4479
TRUTH_SE_PP_EXPECTED = 0.1318
TIE_BAND_PP = 0.1318

# %% [markdown]
# **`find_data_file`** looks for `data/karlan_list_2007.dta` in the current folder and its parents,
# so the same code works from the repo root, from `notebooks/` and from `build/`.

# %%
def find_data_file(name=DATA_FILE):
    here = Path.cwd().resolve()
    for folder in [here, *here.parents]:
        candidate = folder / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"{name} not found in {here} or any parent folder")

# %% [markdown]
# **`load_data`** reads the file with numeric factor codes, checks its SHA-256 and prints it.
# Codes: `ratio` 0 = control, 1 to 3 = 1:1 to 3:1; `size` 0 = control, 1 = 25k, 2 = 50k,
# 3 = 100k dollars, 4 = unstated; `ask` 0 = control, 1 = 1x, 2 = 1.25x, 3 = 1.5x (spec §12.2).

# %%
def load_data(path=None, verbose=True):
    path = Path(path) if path is not None else find_data_file()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != DATA_SHA256:
        raise ValueError(f"SHA-256 mismatch for {path.name}: {digest}")
    if verbose:
        print(f"Loaded {path.name}, SHA-256 {digest} (matches the spec)")
    return pd.read_stata(path, convert_categoricals=False)

# %% [markdown]
# **`complete_cases`** keeps the 48,899 rows with all 8 core covariates, in file order (spec §3, §6.4).

# %%
def complete_cases(df):
    return df.dropna(subset=CORE_COVARIATES).reset_index(drop=True)

# %% [markdown]
# **`with_features`** returns a copy with the two log features used by every estimator (spec §6.2).

# %%
def with_features(df):
    out = df.copy()
    out["log_hpa"] = np.log1p(out["hpa"])
    out["log_freq"] = np.log1p(out["freq"])
    return out

# %% [markdown]
# **`difference_in_means_pp`** gives the difference in means of a 0/1 outcome, in percentage points,
# with the unpooled (Neyman) standard error.

# %%
def difference_in_means_pp(y, t):
    y = np.asarray(y, dtype=float)
    t = np.asarray(t).astype(bool)
    y1, y0 = y[t], y[~t]
    estimate = y1.mean() - y0.mean()
    se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
    return 100 * estimate, 100 * se

# %% [markdown]
# **The truth** (spec §3): recomputed from the data every run and checked against the pre-registered values.

# %%
_cc = complete_cases(load_data(verbose=False))
TRUTH_PP, TRUTH_SE_PP = difference_in_means_pp(_cc.gave, _cc.treatment)
assert abs(TRUTH_PP - TRUTH_PP_EXPECTED) < 5e-5 and abs(TRUTH_SE_PP - TRUTH_SE_PP_EXPECTED) < 5e-5
del _cc
__all__ += ["TRUTH_PP", "TRUTH_SE_PP"]

# %% [markdown]
# **Run mode and results paths** (spec §12.5, §12.8). `RUN_MODE` comes from the environment
# (`dev`, `full` or `cache`; default `dev`). In `dev`, everything written goes under `results/dev/`,
# so dev runs never touch the committed results.

# %%
RUN_MODE = os.environ.get("RUN_MODE", "dev")
if RUN_MODE not in ("dev", "full", "cache"):
    raise ValueError(f"RUN_MODE must be dev, full or cache, not {RUN_MODE!r}")
REPO_ROOT = find_data_file().parents[1]
RESULTS_DIR = REPO_ROOT / "results"


def results_path(name, dev=None):
    """Path under results/ (or results/dev/ in dev mode) for a §12.8 file name like 'refuters.csv'."""
    dev = (RUN_MODE == "dev") if dev is None else dev
    path = (RESULTS_DIR / "dev" / name) if dev else (RESULTS_DIR / name)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


__all__ += ["RUN_MODE", "REPO_ROOT", "RESULTS_DIR", "results_path"]

# %% [markdown]
# **`record_key`** writes one slide number into `key_numbers.csv` (spec §12.6, §12.8), replacing any
# earlier row with the same key. Keys are lowercase snake_case, for example `bias_a_e8_pp`.

# %%
KEY_UNITS = ("pp", "per1000", "usd", "p", "pct", "n", "ratio", "id")


def record_key(key, value, unit, source):
    if unit not in KEY_UNITS:
        raise ValueError(f"unit {unit!r} not in {KEY_UNITS}")
    if key != key.lower() or " " in key:
        raise ValueError(f"key {key!r} must be lowercase snake_case")
    path = results_path("key_numbers.csv")
    table = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["key", "value", "unit", "source"])
    table = table[table.key != key]
    row = pd.DataFrame([{"key": key, "value": value, "unit": unit, "source": source}])
    table = pd.concat([table, row], ignore_index=True).sort_values("key")
    table.to_csv(path, index=False)


__all__ += ["KEY_UNITS", "record_key"]

# %% [markdown]
# **Plot style and `save_figure`** (spec §12.4, §12.8). Every figure uses this style and is saved
# under one of the fixed names at 13.33 × 7.5 in, dpi 150. Owned by workstream D.

# %%
FIGURE_NAMES = (
    "fig01_osrct_diagram", "fig02_overlap_A0", "fig03_dag_rct", "fig04_dag_C_true_vs_convenient",
    "fig05_scoreboard", "fig06_diagnostics_crosstab", "fig07_sensitivity_C0", "fig08_red_blue",
    "fig09_policy_lists", "fig10_balance_smd", "fig11_ratio_partworths", "fig12_overlap_by_scenario",
)
FIGSIZE = (13.33, 7.5)


def set_plot_style():
    import matplotlib.pyplot as plt

    plt.style.use("default")  # importing causalml switches matplotlib to "fivethirtyeight" for the whole session
    plt.rcParams.update({"figure.figsize": FIGSIZE, "figure.dpi": 100, "savefig.dpi": 150,
                         "font.size": 14, "axes.spines.top": False, "axes.spines.right": False})


def save_figure(fig, name):
    if name not in FIGURE_NAMES:
        raise ValueError(f"{name!r} is not a §12.8 figure name")
    path = results_path(f"figures/{name}.png")
    fig.set_size_inches(*FIGSIZE)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


__all__ += ["FIGURE_NAMES", "FIGSIZE", "set_plot_style", "save_figure"]

# %% [markdown]
# ## OSRCT sampler [C1] (spec §6.1 to §6.4)
# Each scenario hides the randomization in its own way. A targeting score gives every person a true
# p(X); a treated person is kept with probability p/2 and a control person with 1 − p, so the kept
# sample looks targeted while its true ATE stays the experiment's. `'Cproxy'` reuses C's draws.

# %%
SCENARIOS = ("A", "B", "C")
ADJUSTMENT_SETS = {
    "A": FEATURES,
    "B": FEATURES,
    "C": [f for f in FEATURES if f not in ("mrm2", "dormant")],
    "Cproxy": [f for f in FEATURES if f != "mrm2"],
    "RCT": FEATURES,
}
N_CC = 48_899  # complete cases (spec §3)
N_DRAWS = 50  # production draws per scenario (spec §6.4)

# %% [markdown]
# **`targeting_score`** is the §6.3 score of each scenario. `z()` standardizes on the 48,899 complete
# cases with the sample SD (`ddof=1`), as in the pilot. Columns are cast to float64 first: the file
# stores `hpa` as float32 and `freq` as int16, and float32 `log1p` can differ between machines.

# %%
def _z(s):
    s = np.asarray(s, dtype=float)
    return (s - s.mean()) / s.std(ddof=1)


def targeting_score(cc, scenario):
    """The §6.3 targeting score for 'A', 'B' or 'C'; z() standardizes on the complete cases."""
    if len(cc) != N_CC:
        raise ValueError(f"targeting scores are defined on the {N_CC:,} complete cases, got {len(cc):,} rows")
    hpa, freq, years, mrm2, dormant = (cc[c].to_numpy(dtype=float) for c in ("hpa", "freq", "years", "mrm2", "dormant"))
    if scenario == "A":
        return _z(np.log1p(freq)) - _z(mrm2) + _z(np.log1p(hpa))
    if scenario == "B":
        return _z(1.5 * ((mrm2 <= 6) & (freq >= 5)) - 1.0 * (dormant == 1) + 0.8 * ((hpa > 50) & (years > 5)))
    if scenario == "C":
        return -1.5 * _z(np.log1p(mrm2))
    raise ValueError(f"unknown scenario {scenario!r}")

# %% [markdown]
# **`targeting_p`** turns the score into the true targeting probability p(X) = logistic(γ · score), with γ = 1.

# %%
def targeting_p(cc, scenario):
    """True targeting probability p(X) for 'A', 'B' or 'C' (array of len(cc))."""
    return 1 / (1 + np.exp(-targeting_score(cc, scenario)))

# %% [markdown]
# **`production_child`** maps a production draw to its child seed in `SeedSequence(20261208).spawn(160)`.
# Children 150 to 159 are for smoke tests and nuisance-quality checks (spec §6.4).

# %%
def production_child(scenario, d):
    """Index into SeedSequence(SEED).spawn(160) for production draw d of 'A', 'B' or 'C'."""
    return {"A": 0, "B": 1, "C": 2}[scenario] * 50 + d

# %% [markdown]
# **`osrct_keep`** draws one sample from one child seed: `u` is uniform, a treated person is kept if
# u < p/2 and a control person if u < 1 − p. It also returns the draw seed, which every learner uses as
# its `random_state` and as the fold seed.

# %%
def osrct_keep(p, treatment, child_index):
    """(keep mask, draw_seed) for one child seed, per spec §6.4."""
    p, treated = np.asarray(p, dtype=float), np.asarray(treatment) == 1
    if len(p) != N_CC or len(treated) != N_CC:
        raise ValueError(f"p and treatment must have the {N_CC:,} complete-case rows in file order")
    child = np.random.SeedSequence(SEED).spawn(160)[child_index]
    u = np.random.default_rng(child).random(N_CC)
    keep = np.where(treated, u < p / 2, u < 1 - p)
    draw_seed = int(child.generate_state(1)[0] % 2**31)
    return keep, draw_seed

# %% [markdown]
# **`build_osrct_draws`** computes the true p and the kept masks of all 150 production draws, in the
# §12.8 layout of `results/osrct_draws.npz`.

# %%
OSRCT_DRAWS = "osrct_draws.npz"


def build_osrct_draws(df):
    """The §12.8 arrays: p_A/B/C (48,899,), keep_A/B/C (50, 48,899) and draw_seed (3, 50)."""
    cc = complete_cases(df)
    arrays = {"draw_seed": np.zeros((len(SCENARIOS), N_DRAWS), dtype=np.uint32)}
    for i, s in enumerate(SCENARIOS):
        p = targeting_p(cc, s)
        arrays[f"p_{s}"] = p
        arrays[f"keep_{s}"] = np.zeros((N_DRAWS, N_CC), dtype=bool)
        for d in range(N_DRAWS):
            arrays[f"keep_{s}"][d], arrays["draw_seed"][i, d] = osrct_keep(p, cc.treatment, production_child(s, d))
    return arrays

# %% [markdown]
# **`write_osrct_draws`** saves those arrays. Like every §12.8 file it goes under `results/dev/` in dev
# mode; the committed `results/osrct_draws.npz` was written once with `RUN_MODE=full` and is never rewritten.

# %%
def write_osrct_draws(df):
    """Write osrct_draws.npz under results/ (results/dev/ in dev mode)."""
    path = results_path(OSRCT_DRAWS)
    np.savez_compressed(path, **build_osrct_draws(df))
    return path

# %% [markdown]
# **`load_draw`** returns one production draw from the committed cache, in every run mode: the kept
# rows with their features, the kept rows' true p and the draw seed.

# %%
_draw_cache = {}


def load_draw(df, scenario, d):
    """(kept rows of with_features(complete_cases(df)), true p of the kept rows, draw_seed)."""
    if not 0 <= d < N_DRAWS:
        raise ValueError(f"production draw d must be in 0..{N_DRAWS - 1}, got {d}")
    s = "C" if scenario == "Cproxy" else scenario
    if not _draw_cache:
        with np.load(results_path(OSRCT_DRAWS, dev=False)) as f:
            _draw_cache.update({k: f[k] for k in f.files})
    keep = _draw_cache[f"keep_{s}"][d]
    rows = with_features(complete_cases(df))[keep].reset_index(drop=True)
    return rows, _draw_cache[f"p_{s}"][keep], int(_draw_cache["draw_seed"][SCENARIOS.index(s), d])


__all__ += ["SCENARIOS", "ADJUSTMENT_SETS", "N_CC", "N_DRAWS", "targeting_score", "targeting_p",
            "production_child", "osrct_keep", "OSRCT_DRAWS", "build_osrct_draws", "write_osrct_draws",
            "load_draw"]

# %% [markdown]
# ## Nuisance helpers [C2] (spec §6.6)
# Every ML estimator shares these three pieces.
#
# **`make_splitter`** gives the seeded 5-fold splitter used for all cross-fitting, so E8 to E10, the
# shared propensity and the DoWhy route see identical folds. It is always an object, never an index list.

# %%
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def make_splitter(draw_seed):
    """StratifiedKFold(5, shuffle=True, random_state=draw_seed). Always an object, never an index list."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=draw_seed)

# %% [markdown]
# **`ClippedClassifier`** wraps a propensity model and clips its output to [0.01, 0.99] (E7, E9, E10).
# scikit-learn and EconML can clone it like any estimator.

# %%
# ClassifierMixin must come first: with BaseEstimator first, sklearn's is_classifier() returns False.
class ClippedClassifier(ClassifierMixin, BaseEstimator):
    """Wraps a classifier; predict_proba clips column 1 to [lo, hi] and sets column 0 = 1 - column 1."""

    def __init__(self, base, lo=0.01, hi=0.99):
        self.base = base
        self.lo = lo
        self.hi = hi

    def fit(self, X, y, **fit_params):
        self.base_ = clone(self.base).fit(X, y, **fit_params)
        self.classes_ = self.base_.classes_
        return self

    def predict_proba(self, X):
        p1 = np.clip(self.base_.predict_proba(X)[:, 1], self.lo, self.hi)
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] > 0.5).astype(int)]

# %% [markdown]
# **`shared_propensity`** is the clipped cross-fitted LightGBM propensity `e_hat`. E11, E12 and the §6.10
# diagnostics use it.

# %%
def shared_propensity(X, T, draw_seed):
    """Clipped cross-fitted LGBM propensity e_hat (spec §6.6), shape (n,)."""
    model = LGBMClassifier(**FROZEN, random_state=draw_seed)
    e_hat = cross_val_predict(model, np.asarray(X), np.asarray(T), cv=make_splitter(draw_seed),
                              method="predict_proba")[:, 1]
    return np.clip(e_hat, 0.01, 0.99)


__all__ += ["make_splitter", "ClippedClassifier", "shared_propensity"]

# %% [markdown]
# ## Estimator interface (spec §6.5 to §6.7)
# Every estimator is a function `f(data, adj, draw_seed, *, p_true=None, e_hat=None)` registered
# under its ID with `@register("E1")`. `data` is the kept rows from `load_draw` (or the RCT complete
# cases with features), `adj` the scenario's adjustment set. It returns
# `dict(estimate_pp=..., ci_lo_pp=..., ci_hi_pp=..., se_pp=...)` in pp, with NaN where the method has
# no CI. Each function converts to numpy itself and builds `make_splitter(draw_seed)` itself.
# [C3] registers R0 to R2 and E1 to E4, [C4a] E5, E5d, E6, E7, [C4b] E8 to E10, [C5] E11 and E12.

# %%
ESTIMATOR_IDS = ("R0", "R1", "R2", "E1", "E2", "E3", "E4", "E5", "E5d", "E6", "E7",
                 "E8", "E9", "E10", "E11", "E12")
CANDIDATES = ("E1", "E8", "E9", "E10")
CPROXY_ESTIMATORS = CANDIDATES
ESTIMATORS = {}


def register(est_id):
    if est_id not in ESTIMATOR_IDS:
        raise ValueError(f"unknown estimator {est_id!r}")

    def wrap(fn):
        ESTIMATORS[est_id] = fn
        return fn

    return wrap


def ci_row(estimate_pp, ci_lo_pp=np.nan, ci_hi_pp=np.nan):
    """Standard return value; se_pp = CI width / (2 × 1.959964) when a CI exists (spec §12.8)."""
    se_pp = (ci_hi_pp - ci_lo_pp) / (2 * 1.959964)
    return dict(estimate_pp=float(estimate_pp), ci_lo_pp=float(ci_lo_pp), ci_hi_pp=float(ci_hi_pp), se_pp=float(se_pp))


__all__ += ["ESTIMATOR_IDS", "CANDIDATES", "CPROXY_ESTIMATORS", "ESTIMATORS", "register", "ci_row"]

# %% [markdown]
# ## EconML meta-learners E5, E5d, E6 and E7 [C4a] (spec §6.5 to §6.7)
# The S, T and X learners are exploration rows: they report no CI. Every outcome-type model is the
# frozen `LGBMRegressor`, also on the 0/1 outcome, because these learners call `.predict()` and a
# classifier would return 0/1 labels (spec §6.6). Each gets numpy arrays with X = the scenario's
# adjustment set (through `_econml_arrays`, defined in the E8 to E10 block below), and the ATE is
# `.ate(X)`, the mean of the CATEs over the kept rows.
#
# **`_frozen_regressor`** is a fresh frozen LightGBM regressor seeded with the draw seed.

# %%
from econml.metalearners import SLearner, TLearner, XLearner
from lightgbm import LGBMRegressor


def _frozen_regressor(draw_seed):
    return LGBMRegressor(**FROZEN, random_state=draw_seed)

# %% [markdown]
# **E5, EconML-S-LGBM.** One model of the outcome on [X, T]. Tree models can split on T rarely, which
# shrinks the effect towards zero; E5d below checks that this is not a settings artefact.

# %%
@register("E5")
def e5_s_learner(data, adj, draw_seed, *, p_true=None, e_hat=None):
    X, T, Y = _econml_arrays(data, adj)
    est = SLearner(overall_model=_frozen_regressor(draw_seed)).fit(Y, T, X=X)
    return ci_row(100 * est.ate(X))

# %% [markdown]
# **E5d, EconML-S-LGBM (defaults).** The same S-learner with LightGBM's default settings, single-threaded
# and seeded. It is a sensitivity row and is not graded (spec §6.5, §6.6).

# %%
@register("E5d")
def e5d_s_learner_defaults(data, adj, draw_seed, *, p_true=None, e_hat=None):
    X, T, Y = _econml_arrays(data, adj)
    est = SLearner(overall_model=LGBMRegressor(n_jobs=1, verbose=-1, random_state=draw_seed)).fit(Y, T, X=X)
    return ci_row(100 * est.ate(X))

# %% [markdown]
# **E6, EconML-T-LGBM.** One outcome model per arm; the CATE is the difference of their predictions.

# %%
@register("E6")
def e6_t_learner(data, adj, draw_seed, *, p_true=None, e_hat=None):
    X, T, Y = _econml_arrays(data, adj)
    est = TLearner(models=_frozen_regressor(draw_seed)).fit(Y, T, X=X)
    return ci_row(100 * est.ate(X))

# %% [markdown]
# **E7, EconML-X-LGBM.** The X-learner weights its two imputed-effect models by a propensity. EconML has
# no way to pass the shared cross-fitted `e_hat`, so it fits its own in-sample, here the clipped frozen
# LightGBM classifier (spec §6.6). That is the one difference from CausalML's E11.

# %%
@register("E7")
def e7_x_learner(data, adj, draw_seed, *, p_true=None, e_hat=None):
    X, T, Y = _econml_arrays(data, adj)
    propensity = ClippedClassifier(LGBMClassifier(**FROZEN, random_state=draw_seed), lo=0.01, hi=0.99)
    est = XLearner(models=_frozen_regressor(draw_seed), cate_models=_frozen_regressor(draw_seed),
                   propensity_model=propensity).fit(Y, T, X=X)
    return ci_row(100 * est.ate(X))


# %% [markdown]
# ## EconML candidates E8 to E10 [C4b] (spec §6.5 to §6.7)
# The three EconML candidates fit their own nuisance models inside EconML, on the shared folds. They
# get X = the scenario's adjustment set, so the number they report is the ATE (spec §6.7).
#
# **`econml_params`** builds each candidate's constructor arguments from `FROZEN` and the shared
# splitter (spec §6.6). The direct calls and the DoWhy route both use it, so the two cannot drift
# apart. `FOREST` holds the pre-registered causal-forest settings, which §8 reuses.

# %%
from econml.dml import CausalForestDML, LinearDML
from econml.dr import LinearDRLearner
from lightgbm import LGBMRegressor

FOREST = dict(n_estimators=500, min_samples_leaf=50, max_samples=0.45, honest=True, n_jobs=1)
ECONML_CLASSES = {"E8": LinearDRLearner, "E9": LinearDML, "E10": CausalForestDML}


def econml_params(est_id, draw_seed):
    """Constructor arguments for E8, E9 or E10, as fresh objects: FROZEN LightGBM nuisances seeded with
    draw_seed, and cv = make_splitter(draw_seed)."""
    outcome = LGBMRegressor(**FROZEN, random_state=draw_seed)
    propensity = LGBMClassifier(**FROZEN, random_state=draw_seed)
    shared = dict(cv=make_splitter(draw_seed), mc_iters=1, random_state=draw_seed)
    if est_id == "E8":
        return dict(model_propensity=propensity, model_regression=outcome, min_propensity=0.01, **shared)
    dml = dict(model_y=outcome, model_t=ClippedClassifier(propensity, lo=0.01, hi=0.99),
               discrete_treatment=True, **shared)
    if est_id == "E9":
        return dml
    if est_id == "E10":
        return dict(dml, **FOREST)
    raise ValueError(f"econml_params covers E8, E9 and E10, got {est_id!r}")

# %% [markdown]
# **`_econml_arrays`** turns a draw into the numpy arrays EconML gets (spec §6.2): X is the adjustment
# set, T and Y are the 0/1 treatment and outcome.

# %%
def _econml_arrays(data, adj):
    return (data[list(adj)].to_numpy(dtype=float), data["treatment"].to_numpy(),
            data["gave"].to_numpy(dtype=float))

# %% [markdown]
# **E8, EconML-DR-LGBM-L.** `LinearDRLearner` with an unclipped LightGBM propensity, which EconML clips
# at `min_propensity=0.01`. The ATE is the mean CATE over the kept rows, with the CI from `ate_interval`.

# %%
@register("E8")
def e8_linear_dr(data, adj, draw_seed, *, p_true=None, e_hat=None):
    X, T, Y = _econml_arrays(data, adj)
    est = LinearDRLearner(**econml_params("E8", draw_seed)).fit(Y, T, X=X)
    lo, hi = est.ate_interval(X, T0=0, T1=1, alpha=0.05)
    return ci_row(100 * est.ate(X, T0=0, T1=1), 100 * lo, 100 * hi)

# %% [markdown]
# **`fit_e9`** returns the fitted E9 `LinearDML`. E9 below reads its ATE, and §7 reads its robustness value.

# %%
def fit_e9(data, adj, draw_seed):
    X, T, Y = _econml_arrays(data, adj)
    return LinearDML(**econml_params("E9", draw_seed)).fit(Y, T, X=X)

# %% [markdown]
# **E9, EconML-R-LGBM-L (LinearDML).** The ATE is the mean CATE over the kept rows, with the CI from
# `ate_interval`.

# %%
@register("E9")
def e9_linear_dml(data, adj, draw_seed, *, p_true=None, e_hat=None):
    X = _econml_arrays(data, adj)[0]
    est = fit_e9(data, adj, draw_seed)
    lo, hi = est.ate_interval(X, alpha=0.05)
    return ci_row(100 * est.ate(X), 100 * lo, 100 * hi)

# %% [markdown]
# **E10, EconML-CF-LGBM (CausalForestDML).** The estimate and CI come only from `ate__inference()`
# (spec §6.7). Its point estimate is the forest's doubly robust ATE (`drate=True`, the default), which is
# a different number from the mean of the forest's CATEs.

# %%
@register("E10")
def e10_causal_forest(data, adj, draw_seed, *, p_true=None, e_hat=None):
    X, T, Y = _econml_arrays(data, adj)
    inference = CausalForestDML(**econml_params("E10", draw_seed)).fit(Y, T, X=X).ate__inference()
    lo, hi = inference.conf_int(alpha=0.05)
    return ci_row(100 * inference.point_estimate.item(), 100 * lo.item(), 100 * hi.item())

# %% [markdown]
# **`econml_route`** fits E8 or E9 through DoWhy's EconML route (spec §6.5), with the same constructor
# arguments, and checks that it reproduces the direct fit's ATE to 1e-9. It returns DoWhy's
# `(model, estimand, estimate)` for the refuters (§7). Read only `estimate.value`, which is on the 0-1
# outcome scale (multiply by 100 for pp): the route's `get_confidence_intervals()` is per unit, and CIs
# come from the direct calls.

# %%
from dowhy import CausalModel

ROUTE_METHODS = {"E8": "backdoor.econml.dr.LinearDRLearner", "E9": "backdoor.econml.dml.LinearDML"}


def econml_route(est_id, data, adj, draw_seed):
    if est_id not in ROUTE_METHODS:
        raise ValueError(f"the DoWhy route covers E8 and E9, got {est_id!r}")
    X, T, Y = _econml_arrays(data, adj)
    direct = ECONML_CLASSES[est_id](**econml_params(est_id, draw_seed)).fit(Y, T, X=X).ate(X)
    model = CausalModel(data=data[["treatment", "gave", *adj]], treatment="treatment", outcome="gave",
                        common_causes=list(adj))
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    estimate = model.estimate_effect(
        estimand, method_name=ROUTE_METHODS[est_id], target_units="ate", effect_modifiers=list(adj),
        method_params={"init_params": econml_params(est_id, draw_seed), "fit_params": {}})
    assert abs(estimate.value - direct) < 1e-9, f"{est_id}: DoWhy route {estimate.value!r}, direct {direct!r}"
    return model, estimand, estimate


__all__ += ["FOREST", "ECONML_CLASSES", "econml_params", "fit_e9", "econml_route"]

# %% [markdown]
# ## CausalML X and R learners E11 and E12 [C5] (spec §6.5 to §6.7)
# Both learners get the shared cross-fitted propensity through `p=e_hat` (spec §6.6). Only the first
# element of `estimate_ate` is used, so their CIs are NaN: CausalML's bounds are ignored (spec §6.7).
#
# **`_causalml_inputs`** gives the same numpy arrays as EconML, plus the propensity. When the caller
# passes no `e_hat`, it computes the shared one, because with `p=None` CausalML would silently fit its
# own ElasticNet propensity.

# %%
from causalml.inference.meta import BaseRRegressor, BaseXRegressor


def _causalml_inputs(data, adj, draw_seed, e_hat):
    X, T, Y = _econml_arrays(data, adj)
    if e_hat is None:
        e_hat = shared_propensity(X, T, draw_seed)
    return X, T, Y, np.asarray(e_hat, dtype=float)

# %% [markdown]
# **E11, CausalML-X-LGBM.** `BaseXRegressor` with the frozen LightGBM as every outcome and CATE model.
# Unlike E7, it gets the cross-fitted propensity instead of fitting one in-sample (spec §6.5).

# %%
@register("E11")
def e11_causalml_x(data, adj, draw_seed, *, p_true=None, e_hat=None):
    X, T, Y, e_hat = _causalml_inputs(data, adj, draw_seed, e_hat)
    learner = BaseXRegressor(learner=LGBMRegressor(**FROZEN, random_state=draw_seed))
    return ci_row(100 * learner.estimate_ate(X, T, Y, p=e_hat)[0].item())

# %% [markdown]
# **E12, CausalML-R-LGBM.** `BaseRRegressor` cannot take our splitter, so it cross-fits on its own
# `KFold(5, shuffle=True, random_state=draw_seed)`, a known deviation from the shared folds (spec §6.6).
# Its constructor rejects `cv_n_jobs`, so single-threading is set after construction (spec §6.12).

# %%
@register("E12")
def e12_causalml_r(data, adj, draw_seed, *, p_true=None, e_hat=None):
    X, T, Y, e_hat = _causalml_inputs(data, adj, draw_seed, e_hat)
    learner = BaseRRegressor(learner=LGBMRegressor(**FROZEN, random_state=draw_seed), n_fold=5,
                             random_state=draw_seed)
    learner.cv_n_jobs = 1
    return ci_row(100 * learner.estimate_ate(X, T, Y, p=e_hat)[0].item())

# %% [markdown]
# ## DoWhy estimators and reference rows [C3] (spec §6.5 to §6.7, Appendix B)
# R0 to R2 and E1 to E4. Every DoWhy model is `CausalModel(data, treatment, outcome, common_causes=adj)`
# with no `graph=` (a graph would silently change the backdoor set) and is estimated with
# `target_units='ate'` and `effect_modifiers=[]`. `fit_e1` also serves the refuters (§7).
#
# **`_dowhy_fit`** builds a fresh model on a fresh copy of the data for every call. This matters:
# DoWhy's propensity-score estimators write a `propensity_score` column into the model's data and
# reuse it if it exists, so sharing one model between methods (or between R2 and E4) would silently
# reuse the first method's clipped propensity.
# It also puts the backdoor set back in the order of `adj`. Without a graph, `identify_effect` builds it
# from a Python `set`, so its order depends on the process's string-hash seed, and the propensity models
# are fitted on the columns in that order. The last bits of the scores then differ from one process to
# the next, and E3's one-to-one matching, where tied scores are common, pairs different donors.

# %%
import statsmodels.api as sm
from dowhy import CausalModel
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _dowhy_fit(data, adj, method_name, method_params=None, confidence_intervals=False):
    """(model, estimand, estimate) from a fresh DoWhy model; the estimate is on the 0-1 outcome scale."""
    model = CausalModel(data=data[["treatment", "gave", *adj]].copy(), treatment="treatment",
                        outcome="gave", common_causes=list(adj))
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    for key, cols in estimand.backdoor_variables.items():
        assert set(cols) == set(adj), (key, cols)
        estimand.backdoor_variables[key] = list(adj)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The copy keyword is deprecated")  # DoWhy 0.14 on pandas 3
        estimate = model.estimate_effect(estimand, method_name=method_name, target_units="ate",
                                         effect_modifiers=[], method_params=method_params,
                                         confidence_intervals=confidence_intervals)
    return model, estimand, estimate

# %% [markdown]
# **`_ps_model`** is the propensity model for E2 to E4: standardize, then an unpenalized logistic
# regression (`C=np.inf`; `penalty=None` prints a FutureWarning in scikit-learn 1.9.1). It is correctly
# specified in scenario A and wrong in B by design (spec §6.6).

# %%
def _ps_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=np.inf, max_iter=2000))

# %% [markdown]
# **R0, naive difference in means.** The confounded answer every method is trying to beat.

# %%
@register("R0")
def r0_naive(data, adj, draw_seed, *, p_true=None, e_hat=None):
    return ci_row(difference_in_means_pp(data["gave"], data["treatment"])[0])

# %% [markdown]
# **R1, oracle-p IPW (Hájek).** Inverse-probability weights from the *true* targeting probability, with
# each arm's weights normalized to sum to one. It is the best any propensity method could do. Without
# `p_true` (the untargeted RCT) every person has the same probability, which reduces R1 to R0.

# %%
@register("R1")
def r1_oracle_ipw(data, adj, draw_seed, *, p_true=None, e_hat=None):
    T = data["treatment"].to_numpy(dtype=float)
    Y = data["gave"].to_numpy(dtype=float)
    p = np.full(len(T), T.mean()) if p_true is None else np.asarray(p_true, dtype=float)
    w1, w0 = T / p, (1 - T) / (1 - p)
    return ci_row(100 * ((w1 * Y).sum() / w1.sum() - (w0 * Y).sum() / w0.sum()))

# %% [markdown]
# **R2, DoWhy default IPW.** Everything left at DoWhy's defaults: `LogisticRegression()`, `ips_weight`
# and clipping at [0.05, 0.95]. It is exempt from the §6.6 clipping rule by design. In DoWhy 0.14,
# `ips_weight` is already Hájek for the ATE (each arm's weighted sum is divided by that arm's weight sum),
# so R2 and E4 differ only in the propensity model and the clipping.

# %%
@register("R2")
def r2_dowhy_default_ipw(data, adj, draw_seed, *, p_true=None, e_hat=None):
    estimate = _dowhy_fit(data, adj, "backdoor.propensity_score_weighting")[2]
    return ci_row(100 * estimate.value)

# %% [markdown]
# **`fit_e1`** fits E1 with DoWhy's `backdoor.linear_regression` and returns `(model, estimand, estimate)`
# for the refuters (§7). `estimate.value` is on the 0-1 scale, and `estimate.get_confidence_intervals()`
# is DoWhy's default (non-robust) interval, which the notebook shows beside the HC2 interval.

# %%
def fit_e1(data, adj):
    return _dowhy_fit(data, adj, "backdoor.linear_regression", confidence_intervals=True)

# %% [markdown]
# **E1, DoWhy-OLS.** The point estimate comes from DoWhy. The official CI is statsmodels OLS with `HC2`
# errors on the identical design (a constant, the treatment and the adjustment set); DoWhy's own CI is
# not heteroskedasticity-robust (spec §6.7).

# %%
@register("E1")
def e1_dowhy_ols(data, adj, draw_seed, *, p_true=None, e_hat=None):
    estimate = fit_e1(data, adj)[2]
    design = sm.add_constant(data[["treatment", *adj]].astype(float), has_constant="add")
    fit = sm.OLS(data["gave"].astype(float), design).fit(cov_type="HC2")
    lo, hi = fit.conf_int(alpha=0.05).loc["treatment"]
    return ci_row(100 * estimate.value, 100 * lo, 100 * hi)

# %% [markdown]
# **E2, DoWhy-PS-Strat-LR.** `num_strata=5`, which DoWhy turns into six rank bins (the two end bins are
# half-width). A bin is dropped when either arm has one or no unit in it (`clipping_threshold=1`). No CI.

# %%
@register("E2")
def e2_ps_stratification(data, adj, draw_seed, *, p_true=None, e_hat=None):
    params = dict(propensity_score_model=_ps_model(), num_strata=5, clipping_threshold=1)
    estimate = _dowhy_fit(data, adj, "backdoor.propensity_score_stratification", params)[2]
    return ci_row(100 * estimate.value)

# %% [markdown]
# **`e2_dropped_strata`** counts the strata E2 drops, from the same fitted propensity and DoWhy's own
# binning: `round(rank / n * 5)`, which gives up to six labels (the two end bins are half-width). A
# stratum is dropped when its smaller arm has at most `clipping_threshold=1` unit. It is computed for
# the notebook, not stored.

# %%
def e2_dropped_strata(data, adj):
    """dict(n_strata=..., n_dropped=...) for E2 on these rows."""
    model = _ps_model().fit(data[list(adj)], data["treatment"])
    ps = pd.Series(model.predict_proba(data[list(adj)])[:, 1], index=data.index)
    strata = ((ps.rank(ascending=True) / len(ps)) * 5).round(0)
    smaller_arm = data["treatment"].groupby(strata).agg(lambda t: min((t == 1).sum(), (t == 0).sum()))
    return dict(n_strata=int(len(smaller_arm)), n_dropped=int((smaller_arm <= 1).sum()))

# %% [markdown]
# **E3, DoWhy-PS-Match-LR.** DoWhy's defaults: one nearest neighbour on the propensity, with replacement.
# No clipping, because matching uses distances. No CI.

# %%
@register("E3")
def e3_ps_matching(data, adj, draw_seed, *, p_true=None, e_hat=None):
    estimate = _dowhy_fit(data, adj, "backdoor.propensity_score_matching",
                          dict(propensity_score_model=_ps_model()))[2]
    return ci_row(100 * estimate.value)

# %% [markdown]
# **E4, DoWhy-PS-IPW-LR.** Hájek (normalized) weights with the propensity clipped to [0.01, 0.99]. No CI.

# %%
@register("E4")
def e4_ps_ipw(data, adj, draw_seed, *, p_true=None, e_hat=None):
    params = dict(propensity_score_model=_ps_model(), weighting_scheme="ips_normalized_weight",
                  min_ps_score=0.01, max_ps_score=0.99)
    estimate = _dowhy_fit(data, adj, "backdoor.propensity_score_weighting", params)[2]
    return ci_row(100 * estimate.value)


__all__ += ["fit_e1", "e2_dropped_strata"]

# %% [markdown]
# ## Draw-level diagnostics [C7d] (spec §6.10)
# These are the checks an analyst can run without an answer key. The loop records them on every draw,
# on the kept rows and the scenario's adjustment set. The three propensity checks use the shared clipped
# propensity `e_hat` (spec §6.6), the same one the estimators see.
#
# **`_max_abs_smd_ipw`** is the largest |SMD| over the adjustment set after Hájek ATE weighting:
# weights 1/e for treated rows and 1/(1 − e) for control rows, normalized within each arm. The weighted
# mean difference is divided by the unweighted pooled SD √((var_T + var_C)/2), as in section 3.1.

# %%
from lightgbm import LGBMRegressor
from sklearn.metrics import roc_auc_score


def _max_abs_smd_ipw(X, T, e_hat):
    X, treated, e_hat = np.asarray(X, dtype=float), np.asarray(T) == 1, np.asarray(e_hat, dtype=float)
    mean_t = np.average(X[treated], axis=0, weights=1 / e_hat[treated])
    mean_c = np.average(X[~treated], axis=0, weights=1 / (1 - e_hat[~treated]))
    pooled_sd = np.sqrt((X[treated].var(axis=0, ddof=1) + X[~treated].var(axis=0, ddof=1)) / 2)
    return float(np.max(np.abs(mean_t - mean_c) / pooled_sd))

# %% [markdown]
# **`_brier_ratio_cv`** fits `LGBMRegressor` on [X, T] out of fold (the draw's splitter, stratified on the
# outcome), clips its predictions to [1e-6, 1 − 1e-6], and divides its Brier score by the constant
# model's, ȳ(1 − ȳ). A ratio of 1.0 or more means the covariates and treatment carry no signal.

# %%
def _brier_ratio_cv(X, T, Y, draw_seed):
    model = LGBMRegressor(**FROZEN, random_state=draw_seed)
    y_hat = cross_val_predict(model, np.column_stack([X, T]), Y, cv=make_splitter(draw_seed))
    y_hat = np.clip(y_hat, 1e-6, 1 - 1e-6)
    return float(np.mean((Y - y_hat) ** 2) / np.mean((Y - Y.mean()) ** 2))

# %% [markdown]
# **`draw_diagnostics`** returns the four `results/diagnostics_draws.csv` values for one draw (spec §12.8).
# `share_ps_outside` is a share between 0 and 1; the flag rules (§6.10) are applied later, in the cross-tab.

# %%
def draw_diagnostics(data, adj, e_hat, draw_seed):
    """dict(share_ps_outside, max_abs_smd_ipw, ps_auc_cv, brier_ratio_cv) for one draw."""
    X = data[list(adj)].to_numpy(dtype=float)
    T, Y = data["treatment"].to_numpy(), data["gave"].to_numpy(dtype=float)
    e_hat = np.asarray(e_hat, dtype=float)
    return dict(share_ps_outside=float(np.mean((e_hat < 0.05) | (e_hat > 0.95))),
                max_abs_smd_ipw=_max_abs_smd_ipw(X, T, e_hat),
                ps_auc_cv=float(roc_auc_score(T, e_hat)),
                brier_ratio_cv=_brier_ratio_cv(X, T, Y, draw_seed))


__all__ += ["draw_diagnostics"]

# %% [markdown]
# ## Benchmark loop [C7] (spec §6.4, §6.12, §12.5, §12.8)
# A *unit* is one (scenario, draw): the kept rows of one OSRCT draw, or the untargeted RCT. A full unit
# (A, B, C or RCT) gives one row per estimator, 16 in all; a C-proxy unit gives the four candidates'.
# Workers compute units in parallel and return their rows; only the parent writes, one unit at a time.
#
# **Names.** The §12.8 columns of the two per-draw files, and the loop's constants.

# %%
import io
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from importlib.metadata import version

BENCHMARK_DRAWS, DIAGNOSTICS_DRAWS, RUN_LOG = "benchmark_draws.csv", "diagnostics_draws.csv", "run_log.json"
DRAW_COLUMNS = ["scenario", "draw", "draw_seed", "estimator", "estimate_pp", "ci_lo_pp", "ci_hi_pp", "se_pp",
                "n_kept", "n_treated", "runtime_s", "git_hash"]
DIAGNOSTIC_COLUMNS = ["scenario", "draw", "share_ps_outside", "max_abs_smd_ipw", "ps_auc_cv", "brier_ratio_cv"]
UNIT_SCENARIOS = ("A", "B", "C", "Cproxy")
DEV_DRAWS = (0, 1, 2)
N_UNITS = len(UNIT_SCENARIOS) * N_DRAWS  # 200 (spec §6.4); the RCT unit comes on top
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

# %% [markdown]
# **`unit_estimators`** lists the estimators a unit of a scenario must have rows for.

# %%
def unit_estimators(scenario):
    """The estimator IDs a unit of this scenario must have rows for: 4 for C-proxy, 16 otherwise."""
    return CPROXY_ESTIMATORS if scenario == "Cproxy" else ESTIMATOR_IDS

# %% [markdown]
# **`benchmark_units`** lists the units each run mode computes.

# %%
def benchmark_units(mode):
    """dev: draws 0 to 2 of A, B, C and C-proxy. full: all 200 units plus the RCT unit (spec §12.5)."""
    draws = DEV_DRAWS if mode == "dev" else range(N_DRAWS)
    units = [(s, d) for s in UNIT_SCENARIOS for d in draws]
    return units + [("RCT", 0)] if mode == "full" else units

# %% [markdown]
# **`git_hash`** is the commit the rows were computed at, so a cache can always be traced to its code. When
# tracked files have uncommitted changes it adds `-dirty-` and 8 hex digits of the diff's SHA-1, so two
# different edits of the same commit never share a hash (dev mode reuses rows only from the same hash).

# %%
def git_hash():
    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout

    head = git("rev-parse", "HEAD").strip() or "unknown"
    diff = git("diff", "HEAD")
    return f"{head}-dirty-{hashlib.sha1(diff.encode()).hexdigest()[:8]}" if diff else head

# %% [markdown]
# **`unit_inputs`** returns what every estimator of one unit receives: the rows, the adjustment set, the
# true p and the draw seed. The RCT unit is the 48,899 complete cases, with `FEATURES`, seed 20261208 and the
# design propensity 2/3 as its true p (spec §6.11, §8). A smoke unit (`d = SMOKE`) takes its rows from
# `smoke_draw` (section "Smoke test" below), so the smoke test runs through this same `run_unit` (§6.12).

# %%
def unit_inputs(df, scenario, d):
    if scenario == "RCT":
        data = with_features(complete_cases(df))
        return data, FEATURES, np.full(len(data), 2 / 3), SEED
    data, p_true, draw_seed = smoke_draw(df, scenario) if d == SMOKE else load_draw(df, scenario, d)
    return data, ADJUSTMENT_SETS[scenario], p_true, draw_seed

# %% [markdown]
# **`run_unit`** computes one unit. It calls `shared_propensity` once and passes the same `e_hat` to every
# estimator and to `draw_diagnostics`. It returns the unit's §12.8 rows, plus its diagnostics row for A, B
# and C (C-proxy and the RCT have none: §6.10 grades A, B and C only). It runs inside a worker process.
# Each estimator and the diagnostics get their own copy of the rows: DoWhy's propensity-score estimators
# write a `propensity_score` column into the frame they get and reuse it if it is already there, so a
# shared frame would hand R2's propensity to E3 and E4.
# An estimator that returns no estimate stops the run with its name and unit: a NaN row would leave the unit
# unfinished, so it would be recomputed on every run and dropped in cache mode without a word.

# %%
_unit_df = []


def run_unit(scenario, d, estimators, code_hash):
    if not _unit_df:
        _unit_df.append(load_data(verbose=False))
    data, adj, p_true, draw_seed = unit_inputs(_unit_df[0], scenario, d)
    X, T = data[list(adj)].to_numpy(dtype=float), data["treatment"].to_numpy()
    e_hat = shared_propensity(X, T, draw_seed)
    rows = []
    for est_id in estimators:
        start = time.perf_counter()
        result = ESTIMATORS[est_id](data.copy(), adj, draw_seed, p_true=p_true, e_hat=e_hat)
        if not np.isfinite(result["estimate_pp"]):
            raise ValueError(f"{est_id} returned no estimate for unit ({scenario}, {d})")
        rows.append(dict(scenario=scenario, draw=d, draw_seed=draw_seed, estimator=est_id, **result,
                         n_kept=len(data), n_treated=int(T.sum()), runtime_s=time.perf_counter() - start,
                         git_hash=code_hash))
    diagnostics = None
    if scenario in SCENARIOS:
        diagnostics = dict(scenario=scenario, draw=d, **draw_diagnostics(data.copy(), adj, e_hat, draw_seed))
    return rows, diagnostics

# %% [markdown]
# **`_read`** reads one per-draw file as a stop may have left it. A missing or 0-byte file is an empty
# table. A last line without its newline was cut by the stop and is dropped. A `draw` that does not parse
# is read as NaN, so its row belongs to no unit.

# %%
def _read(path, columns):
    path = Path(path)
    text = path.read_text() if path.exists() else ""
    text = text[: text.rfind("\n") + 1]
    if not text.strip():
        return pd.DataFrame(columns=columns)
    table = pd.read_csv(io.StringIO(text), dtype={"scenario": str})
    table["draw"] = pd.to_numeric(table["draw"], errors="coerce")
    return table

# %% [markdown]
# **`complete_units`** keeps only finished units: a unit counts as done only if it has a row for every
# estimator it must have, none of those rows is missing a value it must have (`VALUE_COLUMNS`; the CI and
# SE may be blank), and, for A, B and C, it has its diagnostics row (spec §6.12). Rows of a partial unit
# are dropped, so that unit is computed again from scratch. Given `code_hash`, rows computed by other code
# do not count (dev mode).

# %%
VALUE_COLUMNS = ["scenario", "draw", "draw_seed", "estimator", "estimate_pp", "n_kept", "n_treated", "runtime_s",
                 "git_hash"]


def complete_units(draws, diagnostics, required, code_hash=None):
    """(set of done (scenario, draw), their draw rows, their diagnostics rows); required(s) lists the IDs.
    With diagnostics=None the diagnostics rows are not checked (cache mode reads only the draw rows)."""
    done = set()
    current = draws if code_hash is None else draws[draws.git_hash == code_hash]
    for (s, d), rows in current.groupby(["scenario", "draw"]):
        whole = not rows[[c for c in VALUE_COLUMNS if c in rows]].isna().any().any()
        has_rows = whole and sorted(rows.estimator) == sorted(required(s))
        has_diag = (diagnostics is None or s not in SCENARIOS
                    or ((diagnostics.scenario == s) & (diagnostics.draw == d)).sum() == 1)
        if has_rows and has_diag:
            done.add((s, int(d)))

    def keep(table):
        if table is None:
            return None
        mask = np.array([(s, d) in done for s, d in zip(table.scenario, table.draw)], dtype=bool)
        if code_hash is not None and "git_hash" in table:
            mask &= (table.git_hash == code_hash).to_numpy()
        return table.loc[mask]

    return done, keep(draws), keep(diagnostics)

# %% [markdown]
# **`_append`** is the parent's only write: one unit's rows, then a flush to disk, so that a run stopped at
# any moment leaves whole units behind it (apart from at most the one being written).

# %%
def _append(path, rows, columns):
    if not rows:
        return
    path = Path(path)
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="") as f:
        pd.DataFrame(rows, columns=columns).to_csv(f, header=new, index=False)
        f.flush()
        os.fsync(f.fileno())

# %% [markdown]
# **`_rewrite`** replaces a file with the finished units only. It writes a temporary file next to it and
# then swaps it in with `os.replace`, so a stop during the rewrite leaves the old file whole.

# %%
def _rewrite(path, table):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        table.to_csv(f, index=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

# %% [markdown]
# **`_machine`** names the chip, core count and OS for the run log.

# %%
def _machine():
    """Chip, core count and OS, without the host name (the log is committed to a public repo)."""
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    return f"{chip or platform.processor() or platform.machine()}, {os.cpu_count()} cores, {platform.platform()}"

# %% [markdown]
# **`write_run_log`** writes `run_log.json` (spec §12.8): the commit, package versions, machine, worker count,
# start, end and runtime of this run. Earlier runs of the same cache are kept under `earlier_runs`. A run
# that computed nothing writes no log, so a rerun never replaces the production run's record.

# %%
LOGGED_PACKAGES = ("dowhy", "econml", "causalml", "lightgbm", "scikit-learn", "numpy", "pandas", "scipy",
                   "statsmodels", "joblib")


def write_run_log(path, start, end, n_workers, code_hash, n_units_computed):
    path = Path(path)
    earlier = json.loads(path.read_text()) if path.exists() else None
    log = dict(git_hash=code_hash, packages={p: version(p) for p in LOGGED_PACKAGES},
               python=platform.python_version(), machine=_machine(),
               n_workers=n_workers, units_computed=n_units_computed,
               start=start.isoformat(timespec="seconds"), end=end.isoformat(timespec="seconds"),
               runtime_min=round((end - start).total_seconds() / 60, 2))
    if earlier:
        log["earlier_runs"] = earlier.pop("earlier_runs", []) + [earlier]
    path.write_text(json.dumps(log, indent=2) + "\n")

# %% [markdown]
# **`run_benchmark`** computes every unit of the run mode that the cache does not already hold (dev or full),
# in parallel with joblib's loky backend, `os.cpu_count() − 1` workers by default. The thread variables are
# set before any worker starts, and every estimator is single-threaded inside its worker (spec §6.12). In
# `full` mode every estimator must be registered; in `dev` mode the ones not registered yet are skipped.
# `paths`, `units` and `estimators` exist for the tests (full mode refuses `estimators`). It returns
# the units it computed. Dev mode counts only rows computed by the current code (`git_hash`), so a rerun
# after an estimator change recomputes them; full mode keeps every finished unit but warns when the cache
# holds rows from other code.

# %%
from joblib import Parallel, delayed


def run_benchmark(mode=None, n_workers=None, units=None, estimators=None, paths=None):
    mode = mode or RUN_MODE
    if mode not in ("dev", "full"):
        raise ValueError(f"run_benchmark computes units in dev or full mode, not {mode!r}")
    missing = [e for e in ESTIMATOR_IDS if e not in ESTIMATORS]
    if mode == "full" and (missing or estimators is not None):
        raise RuntimeError(f"full mode runs every estimator; not registered: {missing or 'none'}")
    if missing:
        print(f"{mode}: skipping estimators not registered yet: {', '.join(missing)}")
    allowed = [e for e in ESTIMATOR_IDS if e in ESTIMATORS and (estimators is None or e in estimators)]

    def required(s):
        return [e for e in unit_estimators(s) if e in allowed]

    names = (BENCHMARK_DRAWS, DIAGNOSTICS_DRAWS, RUN_LOG)
    paths = paths or {name: results_path(name, dev=(mode == "dev")) for name in names}
    code_hash, start = git_hash(), datetime.now(timezone.utc)
    done, draws, diagnostics = complete_units(_read(paths[BENCHMARK_DRAWS], DRAW_COLUMNS),
                                              _read(paths[DIAGNOSTICS_DRAWS], DIAGNOSTIC_COLUMNS), required,
                                              code_hash=code_hash if mode == "dev" else None)
    other = sorted(set(draws.git_hash.astype(str)) - {code_hash})
    if other:
        print(f"WARNING: the cache holds rows computed by other code ({', '.join(other)}); "
              f"this run is {code_hash}")
    for name, table in ((BENCHMARK_DRAWS, draws), (DIAGNOSTICS_DRAWS, diagnostics)):
        if Path(paths[name]).exists():  # rewrite without partial units before appending
            _rewrite(paths[name], table)
    todo = [u for u in (units or benchmark_units(mode)) if u not in done]
    n_workers = n_workers or max(1, (os.cpu_count() or 2) - 1)
    for var in THREAD_VARIABLES:
        os.environ[var] = "1"
    print(f"{mode}: {len(done)} units in the cache, computing {len(todo)} on {n_workers} workers")
    tasks = (delayed(run_unit)(s, d, required(s), code_hash) for s, d in todo)
    for rows, diag in Parallel(n_jobs=n_workers, backend="loky", return_as="generator_unordered")(tasks):
        _append(paths[DIAGNOSTICS_DRAWS], [diag] if diag else [], DIAGNOSTIC_COLUMNS)
        _append(paths[BENCHMARK_DRAWS], rows, DRAW_COLUMNS)
    if todo:
        write_run_log(paths[RUN_LOG], start, datetime.now(timezone.utc), n_workers, code_hash, len(todo))
    return todo

# %% [markdown]
# **`load_benchmark`** is cache mode (spec §12.5): it reads a cache, never adds to it, and prints where the
# rows came from. Only finished units are returned; the count is out of the 200 OSRCT units. The date is
# the end of the last run that computed units, and the runtime is the total over those runs (a resumed
# run adds its minutes to the first one's).

# %%
def load_benchmark(draws_path=None, log_path=None, estimators=None):
    draws_path = Path(draws_path or results_path(BENCHMARK_DRAWS, dev=False))
    log_path = Path(log_path or draws_path.with_name(RUN_LOG))

    def required(s):  # estimators= narrows the required rows, for tests only
        return [e for e in unit_estimators(s) if estimators is None or e in estimators]

    done, draws, _ = complete_units(_read(draws_path, DRAW_COLUMNS), None, required)
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    runs = [r for r in log.pop("earlier_runs", []) + [log] if r.get("units_computed")]
    end = runs[-1]["end"][:10] if runs else "unknown date"
    runtime = round(sum(r["runtime_min"] for r in runs), 2) if runs else "unknown"
    hashes = ", ".join(sorted(draws.git_hash.astype(str).unique())) or "none"
    k = sum(s != "RCT" for s, _ in done)
    print(f"loaded {k}/{N_UNITS} units generated by this code at commit {hashes} on {end}, runtime {runtime} min")
    return draws

# %% [markdown]
# **`recheck_cache`** is the export's check that the cache came from this code on this machine (spec §12.5):
# it recomputes draws 0 to 2 of scenario A and compares `estimate_pp`, `ci_lo_pp` and `ci_hi_pp` with the
# cached rows to 1e-9, reading blank CIs as NaN. It raises if any value differs.

# %%
def recheck_cache(draws_path, scenario="A", draws=DEV_DRAWS):
    cached = _read(draws_path, DRAW_COLUMNS)
    cached = cached[(cached.scenario == scenario) & cached.draw.isin(draws)]
    code_hash = git_hash()
    for d in draws:
        old = cached[cached.draw == d].set_index("estimator").sort_index()
        if old.empty:
            raise AssertionError(f"the cache has no rows for {scenario} draw {d}")
        rows, _ = run_unit(scenario, d, list(old.index), code_hash)
        new = pd.DataFrame(rows).set_index("estimator").sort_index()
        for col in ("estimate_pp", "ci_lo_pp", "ci_hi_pp"):
            a, b = new[col].to_numpy(dtype=float), old[col].to_numpy(dtype=float)
            if not np.allclose(a, b, rtol=0, atol=1e-9, equal_nan=True):
                bad = list(new.index[~np.isclose(a, b, rtol=0, atol=1e-9, equal_nan=True)])
                raise AssertionError(f"{scenario} draw {d}: {col} differs from the cache for {bad}")
    print(f"recheck OK: {scenario} draws {list(draws)} reproduce the cache to 1e-9")


__all__ += ["BENCHMARK_DRAWS", "DIAGNOSTICS_DRAWS", "RUN_LOG", "DRAW_COLUMNS", "DIAGNOSTIC_COLUMNS",
            "UNIT_SCENARIOS", "DEV_DRAWS", "N_UNITS", "VALUE_COLUMNS", "unit_estimators", "benchmark_units",
            "git_hash", "unit_inputs", "run_unit", "complete_units", "write_run_log", "run_benchmark", "load_benchmark",
            "recheck_cache"]

# %% [markdown]
# ## Smoke test [C8] (spec §6.6, §6.12)
# Before the production run, one unit per scenario goes through the production code: the smoke test times
# every estimator, checks every CI path and projects the run's wall time. It also records the nuisance
# quality once (§6.6). Smoke units are never written to the §12.8 files.
#
# **`smoke_draw`** draws the smoke unit of A, B or C from children 150, 151 and 152 of
# `SeedSequence(20261208).spawn(160)`, with the production sampler. C-proxy reuses child 152's mask and draw
# seed, as the production C-proxy units reuse C's (§6.4).

# %%
SMOKE = "smoke"
SMOKE_CHILDREN = {"A": 150, "B": 151, "C": 152, "Cproxy": 152}


def smoke_draw(df, scenario):
    """(kept rows of with_features(complete_cases(df)), true p of the kept rows, draw_seed) of a smoke unit."""
    cc = complete_cases(df)
    p = np.asarray(targeting_p(cc, "C" if scenario == "Cproxy" else scenario), dtype=float)
    keep, draw_seed = osrct_keep(p, cc.treatment, SMOKE_CHILDREN[scenario])
    return with_features(cc)[keep].reset_index(drop=True), p[keep], draw_seed

# %% [markdown]
# **`check_ci_paths`** checks one unit's rows against the CI contract (§6.7): each candidate (E1, E8, E9,
# E10) has a finite interval around its estimate and a positive SE, and no other estimator has an interval.
# It returns the problems it finds, an empty list when every path works.

# %%
def check_ci_paths(rows):
    problems = []
    for r in rows:
        lo, est, hi, se = (float(r[k]) for k in ("ci_lo_pp", "estimate_pp", "ci_hi_pp", "se_pp"))
        where = f"{r['scenario']}/{r['estimator']}"
        if r["estimator"] in CANDIDATES:
            if not (np.isfinite([lo, hi, se]).all() and lo < est < hi and se > 0):
                problems.append(f"{where}: CI ({lo}, {hi}) and SE {se} around the estimate {est}")
        elif np.isfinite([lo, hi, se]).any():
            problems.append(f"{where}: not a candidate but has a CI or SE")
    return problems

# %% [markdown]
# **`project_runtime`** is the §6.12 projection of the production run's wall time, in hours:
# (150 × full-unit time + 50 × C-proxy-unit time) / `n_workers`, where the full-unit time is the mean of the
# A, B and C smoke units. Over `RUN_BUDGET_H` hours, the §6.12 cuts (CausalForestDML trees 500 → 200, then
# folds 5 → 3) go to an amendment before the run (§18).

# %%
RUN_BUDGET_H = 4


def project_runtime(unit_seconds, n_workers):
    """unit_seconds maps 'A', 'B', 'C' and 'Cproxy' to one unit's wall time in seconds."""
    full = np.mean([unit_seconds[s] for s in SCENARIOS])
    return (len(SCENARIOS) * N_DRAWS * full + N_DRAWS * unit_seconds["Cproxy"]) / n_workers / 3600

# %% [markdown]
# **`_timed_smoke_unit`** runs one smoke unit through `run_unit` inside a worker and times the whole unit, so
# the time includes the shared propensity and the diagnostics, not only the estimators.

# %%
def _timed_smoke_unit(scenario, estimators, code_hash):
    start = time.perf_counter()
    rows, _ = run_unit(scenario, SMOKE, estimators, code_hash)
    return scenario, rows, time.perf_counter() - start

# %% [markdown]
# **`smoke_test`** runs the four smoke units in loky worker processes, after setting the thread variables, as
# `run_benchmark` does (§6.12). Called without `estimators` (the real smoke test), it needs every estimator
# registered; `estimators` exists for the tests. Every CI path must work. It returns the seconds per
# estimator and unit, and the projected hours for `n_workers` (default `os.cpu_count() − 1`, as in the
# production run).

# %%
def smoke_test(n_workers=None, estimators=None):
    missing = [e for e in ESTIMATOR_IDS if e not in ESTIMATORS]
    if missing and estimators is None:
        raise RuntimeError(f"the smoke test runs every estimator; not registered: {missing}")
    n_workers = n_workers or max(1, (os.cpu_count() or 2) - 1)
    for var in THREAD_VARIABLES:
        os.environ[var] = "1"
    code_hash = git_hash()
    tasks = [delayed(_timed_smoke_unit)(s, [e for e in unit_estimators(s) if estimators is None or e in estimators],
                                        code_hash) for s in UNIT_SCENARIOS]
    results = Parallel(n_jobs=len(tasks), backend="loky")(tasks)
    problems = [p for _, rows, _ in results for p in check_ci_paths(rows)]
    if problems:
        raise AssertionError("CI paths failed: " + "; ".join(problems))
    unit_seconds = {s: seconds for s, _, seconds in results}
    rows = pd.DataFrame([r for _, unit_rows, _ in results for r in unit_rows])
    times = rows.pivot(index="estimator", columns="scenario", values="runtime_s")
    times = times.reindex(index=[e for e in ESTIMATOR_IDS if e in times.index], columns=list(UNIT_SCENARIOS))
    times.loc["other (propensity, diagnostics, data)"] = pd.Series(unit_seconds) - times.sum()
    times.loc["unit total"] = pd.Series(unit_seconds)
    hours = project_runtime(unit_seconds, n_workers)
    print(f"smoke test at {code_hash} on {_machine()}: n_workers = {n_workers}, projected {hours:.2f} h "
          f"(budget {RUN_BUDGET_H} h){', OVER BUDGET' if hours > RUN_BUDGET_H else ''}")
    return times, hours

# %% [markdown]
# **`nuisance_quality`** is the §6.6 recorded check, computed once on smoke child 150 (scenario A): the
# outcome model's Brier score and log-loss, and the propensity AUC, the first two next to a constant model
# that predicts the mean. The outcome model is the §6.10 Brier diagnostic's: a cross-fitted `LGBMRegressor`
# on [X, T], with predictions clipped to [1e-6, 1 − 1e-6]. A regressor can predict below 0 on a 0/1
# outcome, and log-loss punishes a clipped prediction for a donor hard, so the share of clipped predictions is
# reported too. The propensity is the shared one.

# %%
from sklearn.metrics import log_loss


def nuisance_quality(df):
    data, _, draw_seed = smoke_draw(df, "A")
    X = data[list(ADJUSTMENT_SETS["A"])].to_numpy(dtype=float)
    T, Y = data["treatment"].to_numpy(), data["gave"].to_numpy(dtype=float)
    model = LGBMRegressor(**FROZEN, random_state=draw_seed)
    raw = cross_val_predict(model, np.column_stack([X, T]), Y, cv=make_splitter(draw_seed))
    y_hat, y_bar = np.clip(raw, 1e-6, 1 - 1e-6), np.full_like(Y, Y.mean())
    return dict(n_kept=len(data),
                outcome_brier=float(np.mean((Y - y_hat) ** 2)), outcome_brier_constant=float(np.mean((Y - y_bar) ** 2)),
                outcome_log_loss=float(log_loss(Y, y_hat)), outcome_log_loss_constant=float(log_loss(Y, y_bar)),
                outcome_share_clipped=float(np.mean(raw != y_hat)),
                propensity_auc=float(roc_auc_score(T, shared_propensity(X, T, draw_seed))))


__all__ += ["SMOKE", "SMOKE_CHILDREN", "smoke_draw", "check_ci_paths", "RUN_BUDGET_H", "project_runtime",
            "smoke_test", "nuisance_quality"]

# %% [markdown]
# ## Metrics and the go-to rule [C10] (spec §6.8, §6.9)
# `metrics_table` has one row per (scenario, estimator) with mean_pp, bias_pp, sd_pp, rmse_pp,
# mcse_bias_pp, pct_bias_removed, coverage_pct, mcse_cov_pct, se_ratio, mcse_seratio, ci_width_pp,
# n_draws, pass_bias, pass_cov, pass_seratio, pass_all and borderline_bias/cov/seratio (pass_* per
# scenario; candidate-only columns NaN elsewhere). `goto` applies §6.9 and returns
# dict(primary, co, fallback, scores). `metrics_keys` lists the §12.8 keys they feed.

# %% [markdown]
# **`_borderline`** is True when a value lies within 2 MC SEs of any of its thresholds (spec §6.8, after
# Morris, White and Crowther 2019), and NA when the value or its MC SE is not finite.

# %%
def _borderline(value, mcse, *thresholds):
    if not (np.isfinite(value) and np.isfinite(mcse)):
        return pd.NA
    return bool(min(abs(value - t) for t in thresholds) <= 2 * mcse)

# %% [markdown]
# **`_metrics_row`** computes the §6.8 metrics of one (scenario, estimator) group of draws. The columns are
# explained under `metrics_table` below.

# %%
def _metrics_row(g, est, truth_pp, naive_mean):
    x = g.estimate_pp.dropna().to_numpy(dtype=float)
    n = len(x)
    mean = x.mean() if n else np.nan
    sd = x.std(ddof=1) if n > 1 else np.nan
    bias = mean - truth_pp
    mcse_bias = sd / np.sqrt(n) if n else np.nan
    row = dict(mean_pp=mean, bias_pp=bias, sd_pp=sd,
               rmse_pp=float(np.sqrt(np.mean((x - truth_pp) ** 2))) if n else np.nan, mcse_bias_pp=mcse_bias,
               pct_bias_removed=100 * (1 - abs(bias) / abs(naive_mean - truth_pp)),
               coverage_pct=np.nan, mcse_cov_pct=np.nan, se_ratio=np.nan, mcse_seratio=np.nan,
               ci_width_pp=np.nan, n_draws=n,
               pass_bias=pd.NA if np.isnan(bias) else bool(abs(bias) <= TIE_BAND_PP),
               pass_cov=pd.NA, pass_seratio=pd.NA, pass_all=pd.NA,
               borderline_bias=_borderline(abs(bias), mcse_bias, TIE_BAND_PP),
               borderline_cov=pd.NA, borderline_seratio=pd.NA)
    if est not in CANDIDATES:
        return row
    ci = g.dropna(subset=["estimate_pp", "ci_lo_pp", "ci_hi_pp"])
    if len(ci):
        cov = float(((ci.ci_lo_pp <= truth_pp) & (truth_pp <= ci.ci_hi_pp)).mean())
        mcse_cov = 100 * np.sqrt(cov * (1 - cov) / len(ci))
        row.update(coverage_pct=100 * cov, mcse_cov_pct=mcse_cov, ci_width_pp=float((ci.ci_hi_pp - ci.ci_lo_pp).mean()),
                   pass_cov=cov >= 0.90, borderline_cov=_borderline(100 * cov, mcse_cov, 90.0))
    if len(ci) and sd > 0:
        se = ci.se_pp.fillna((ci.ci_hi_pp - ci.ci_lo_pp) / (2 * 1.959964))  # §12.8's definition of se_pp
        ratio = float(se.mean()) / sd
        mcse_ratio = ratio / np.sqrt(2 * (n - 1))
        row.update(se_ratio=ratio, mcse_seratio=mcse_ratio, pass_seratio=0.9 <= ratio <= 1.6,
                   borderline_seratio=_borderline(ratio, mcse_ratio, 0.9, 1.6))
    flags = [row["pass_bias"], row["pass_cov"], row["pass_seratio"]]
    row["pass_all"] = pd.NA if any(f is pd.NA for f in flags) else bool(all(flags))
    return row

# %% [markdown]
# **`metrics_table`** computes the §6.8 metrics for every (scenario, estimator) in a draws table with the
# `results/benchmark_draws.csv` columns (§12.8). Rows are indexed by (scenario, estimator) in the order A, B,
# C, C-proxy and `ESTIMATOR_IDS`; the index levels are ordered categoricals, so `unstack` keeps that order.
# - `n_draws` counts the draws with an estimate. The MC SEs of the bias and of the SE ratio use it, never a
#   hardcoded 50. Coverage, its MC SE, the CI width and the reported SE use the draws that have a CI, which is
#   the same set unless a CI is missing.
# - `sd_pp` is the empirical SD (ddof = 1). `rmse_pp` is the root mean squared error against the truth.
# - `pct_bias_removed` is 100 × (1 − |mean − truth| / |mean of R0 − truth|), from the draw means within each
#   scenario. C-proxy has no R0 rows, so it uses C's naive mean, as §6.4 says.
# - The candidate columns (coverage, SE ratio, CI width) and their pass and borderline flags are NA for the
#   other estimators. So is `pass_all`, because only candidates are eligible (§6.9).
# - The flags are pandas `boolean`. NA means "not eligible" or "cannot be computed" (for example an SE ratio
#   with a zero SD), so use `.fillna(False)` before `if` or `np.where`.
# - The §6.11 RCT unit is a single draw, not a 50-draw scenario, so it is left out. Duplicate
#   (scenario, draw, estimator) rows raise an error, because they would shrink every MC SE.

# %%
def metrics_table(draws, truth_pp=TRUTH_PP):
    d = draws[draws.scenario != "RCT"]
    if d.empty:
        raise ValueError("draws has no A, B, C or Cproxy rows")
    if d.duplicated(["scenario", "draw", "estimator"]).any():
        raise ValueError("draws has duplicate (scenario, draw, estimator) rows")
    naive = d[d.estimator == "R0"].groupby("scenario").estimate_pp.mean()
    if "C" in naive.index and "Cproxy" not in naive.index:
        naive["Cproxy"] = naive["C"]  # §6.4: C-proxy's naive estimate equals C's
    rows = [dict(scenario=s, estimator=e, **_metrics_row(g, e, truth_pp, naive.get(s, np.nan)))
            for (s, e), g in d.groupby(["scenario", "estimator"], sort=False)]
    flags = [c for c in rows[0] if c.startswith(("pass_", "borderline_"))]
    table = pd.DataFrame(rows).astype({c: "boolean" for c in flags})
    for col, known in (("scenario", ["A", "B", "C", "Cproxy"]), ("estimator", list(ESTIMATOR_IDS))):
        present = set(table[col])
        cats = [v for v in known if v in present] + sorted(present - set(known))
        table[col] = pd.Categorical(table[col], categories=cats, ordered=True)
    return table.set_index(["scenario", "estimator"]).sort_index()

# %% [markdown]
# **`goto`** applies the §6.9 rule to a `metrics_table`. Only scenarios A and B count.
# - A candidate passes when `pass_all` holds in both A and B. Its score is (RMSE_A + RMSE_B) / 2, unrounded.
# - The band holds the passers within `TIE_BAND_PP` of the best passing score.
# - The primary go-to is the best-scoring E8, E9 or E10 in the band, else the best-scoring passer. The co-go-to
#   is the best-scoring remaining passer in the band.
# - With no passer, `fallback` is the candidate with the smallest max(|bias_A|, |bias_B|).
# - Equal scores are ordered as in `CANDIDATES`. `scores` covers every candidate with A and B rows, and the
#   function prints the candidates it had to leave out (in dev runs, before every estimator is registered).

# %%
def goto(metrics):
    def at(scenario, est, col):
        return metrics.loc[(scenario, est), col]

    def passes(est):
        return all(pd.notna(at(s, est, "pass_all")) and bool(at(s, est, "pass_all")) for s in ("A", "B"))

    cands = [e for e in CANDIDATES if ("A", e) in metrics.index and ("B", e) in metrics.index]
    if missing := [e for e in CANDIDATES if e not in cands]:
        print(f"goto: no A and B rows for {', '.join(missing)}, so they are not scored")
    if not cands:
        raise ValueError("goto needs A and B rows for at least one candidate")
    scores = {e: float((at("A", e, "rmse_pp") + at("B", e, "rmse_pp")) / 2) for e in cands}
    passed = [e for e in cands if passes(e)]
    if not passed:
        worst_bias = {e: max(abs(at("A", e, "bias_pp")), abs(at("B", e, "bias_pp"))) for e in cands}
        known = [e for e in cands if np.isfinite(worst_bias[e])]
        fallback = min(known, key=lambda e: worst_bias[e]) if known else None
        return dict(primary=None, co=None, fallback=fallback, scores=scores)
    ranked = sorted(passed, key=lambda e: scores[e])
    band = [e for e in ranked if scores[e] - scores[ranked[0]] <= TIE_BAND_PP]
    primary = next((e for e in band if e in ("E8", "E9", "E10")), ranked[0])
    co = next((e for e in band if e != primary), None)
    return dict(primary=primary, co=co, fallback=None, scores=scores)

# %% [markdown]
# **`metrics_keys`** lists C10's slide numbers for `record_key` (spec §12.6, §12.8) from a `metrics_table` and
# its `goto` result. Scenario and ID are lowercase (`cproxy` for C-proxy), and a key whose value is NA is left out.
# - Every (scenario, estimator): `bias_<scen>_<id>_pp`, its MC SE `mcse_bias_<scen>_<id>_pp`, `rmse_<scen>_<id>_pp`
#   and `pct_bias_removed_<scen>_<id>_pct`.
# - The candidates: `cov_<scen>_<id>_pct` and `seratio_<scen>_<id>`, their MC SEs `mcse_cov_<scen>_<id>_pct` and
#   `mcse_seratio_<scen>_<id>`, and the §6.9 score `score_<id>_pp`.
# - Every scenario: `n_draws_<scen>_n`, its completed draws, and `naive_<scen>_pp`, R0's mean (C's for C-proxy, §6.4).
# - `goto_ids`: the go-to IDs, primary first, as `E9;E8`. It is empty when no candidate passes, because the
#   least-bad fallback is not a go-to (§6.9); an empty value reads back from the CSV as NaN.
# - The MC SE, `% bias removed` (beyond E2), score and draw-count keys are new (§12.8 allows new keys by PR). The
#   full-scoreboard and tie-rule backup slides show them.

# %%
_METRIC_KEYS = (("bias", "bias_pp", "pp"), ("mcse_bias", "mcse_bias_pp", "pp"), ("rmse", "rmse_pp", "pp"),
                ("pct_bias_removed", "pct_bias_removed", "pct"), ("cov", "coverage_pct", "pct"),
                ("mcse_cov", "mcse_cov_pct", "pct"), ("seratio", "se_ratio", "ratio"),
                ("mcse_seratio", "mcse_seratio", "ratio"))


def metrics_keys(metrics, result):
    keys = []
    for (s, e), m in metrics.iterrows():
        for name, col, unit in _METRIC_KEYS:
            suffix = "" if unit == "ratio" else f"_{unit}"
            if pd.notna(m[col]):
                keys.append((f"{name}_{s.lower()}_{e.lower()}{suffix}", float(m[col]), unit))
    for s, n in metrics.n_draws.groupby(level="scenario", observed=True).max().items():
        keys.append((f"n_draws_{s.lower()}_n", int(n), "n"))
        naive_from = "C" if s == "Cproxy" else s  # §6.4: C-proxy's naive estimate is C's
        if (naive_from, "R0") in metrics.index and pd.notna(naive := metrics.loc[(naive_from, "R0"), "mean_pp"]):
            keys.append((f"naive_{s.lower()}_pp", float(naive), "pp"))
    keys += [(f"score_{e.lower()}_pp", v, "pp") for e, v in result["scores"].items() if np.isfinite(v)]
    keys.append(("goto_ids", ";".join(e for e in (result["primary"], result["co"]) if e), "id"))
    return keys


__all__ += ["metrics_table", "goto", "metrics_keys"]

# %% [markdown]
# ## Scoreboard tables [D4a] (spec §6.5, §6.7, §6.8, §6.13)
# These functions only arrange and round what `metrics_table` and the draws already hold: pp to 2 decimals
# (spec §13), and, our choice, percentages to 1 decimal and ratios to 2. The tables are strings, ready to show; the
# numbers behind them stay in `metrics_table`. An estimator with no rows in the draws gets no row.
#
# **`METHODS`** gives each estimator's §6.5 display name, its library and the family that groups it in
# `fig05_scoreboard`. `NOT_GRADED` holds the reference rows and the E5d sensitivity row. `CONFOUNDERS` and
# `SUBGROUPS` fill the CarPricing columns: the DoWhy rows adjust for the scenario's set with no effect
# modifiers; the EconML and CausalML rows get the same set as X (spec §6.7), so it is both.

# %%
METHODS = {  # id: (display name, library, family)
    "R0": ("Naive difference in means", "numpy", "Reference"),
    "R1": ("Oracle-p IPW (Hájek, true p)", "numpy", "Reference"),
    "R2": ("DoWhy default IPW", "DoWhy", "Reference"),
    "E1": ("DoWhy-OLS", "DoWhy", "Regression"),
    "E2": ("DoWhy-PS-Strat-LR", "DoWhy", "Propensity score"),
    "E3": ("DoWhy-PS-Match-LR", "DoWhy", "Propensity score"),
    "E4": ("DoWhy-PS-IPW-LR", "DoWhy", "Propensity score"),
    "E5": ("EconML-S-LGBM", "EconML", "Meta-learners"),
    "E5d": ("EconML-S-LGBM (defaults)", "EconML", "Meta-learners"),
    "E6": ("EconML-T-LGBM", "EconML", "Meta-learners"),
    "E7": ("EconML-X-LGBM", "EconML", "Meta-learners"),
    "E11": ("CausalML-X-LGBM", "CausalML", "Meta-learners"),
    "E8": ("EconML-DR-LGBM-L", "EconML", "Doubly robust and DML"),
    "E9": ("EconML-R-LGBM-L (LinearDML)", "EconML", "Doubly robust and DML"),
    "E10": ("EconML-CF-LGBM (CausalForestDML)", "EconML", "Doubly robust and DML"),
    "E12": ("CausalML-R-LGBM", "CausalML", "Doubly robust and DML"),
}
FAMILIES = ("Reference", "Regression", "Propensity score", "Meta-learners", "Doubly robust and DML")
NOT_GRADED = ("R0", "R1", "R2", "E5d")
_ADJ = "8 features (C: 6; C-proxy: 7)"
CONFOUNDERS = {"R0": "none", "R1": "none (true p)"}
SUBGROUPS = {e: _ADJ for e in ("E5", "E5d", "E6", "E7", "E8", "E9", "E10", "E11", "E12")}

# %% [markdown]
# **`_fmt`** rounds a number for a table and gives an empty string for NaN or NA.

# %%
def _fmt(x, nd=2):
    return "" if x is None or pd.isna(x) else f"{round(float(x), nd) + 0.0:.{nd}f}"  # + 0.0: no "-0.00"

# %% [markdown]
# **`_get`** reads one `metrics_table` cell, NaN when the (scenario, estimator) row is absent.

# %%
def _get(metrics, scenario, est, col):
    return metrics.loc[(scenario, est), col] if (scenario, est) in metrics.index else np.nan

# %% [markdown]
# **`mean_ci`** is the mean 95% CI of each candidate in each scenario: the mean lower and upper bounds over
# the draws that have an estimate and both bounds, the same draws `metrics_table` uses for coverage.

# %%
def mean_ci(draws):
    d = draws[(draws.scenario != "RCT") & draws.estimator.isin(CANDIDATES)]
    d = d.dropna(subset=["estimate_pp", "ci_lo_pp", "ci_hi_pp"])
    return d.groupby(["scenario", "estimator"])[["ci_lo_pp", "ci_hi_pp"]].mean()

# %% [markdown]
# **`cell_status`** says, for each (scenario, estimator) of a `metrics_table`, whether the cell passes and
# whether it is borderline (spec §6.8, §6.9). A candidate passes on all three criteria (`pass_all`); an
# exploration row, which has no CI, on its bias alone (`pass_bias`). The reference and E5d rows are "not
# graded". "n/a" means a criterion could not be computed.
#
# A cell is borderline when its pass/fail could flip within 2 MC SEs (§6.8 marks values; this is our rule
# for cells): a pass when any of its criteria is borderline, a fail when every criterion it fails is. So a
# decisive fail stays unmarked even when another of its values sits near a threshold. `_CRITERIA` pairs each
# criterion's pass flag with its borderline flag; an exploration row uses the first pair, bias, alone.

# %%
_CRITERIA = (("pass_bias", "borderline_bias"), ("pass_cov", "borderline_cov"), ("pass_seratio", "borderline_seratio"))


def cell_status(metrics):
    rows = []
    for (s, e), m in metrics.iterrows():
        if e in NOT_GRADED:
            rows.append(dict(scenario=s, estimator=e, status="not graded", borderline=False))
            continue
        criteria = _CRITERIA if e in CANDIDATES else _CRITERIA[:1]
        flag = m["pass_all"] if e in CANDIDATES else m["pass_bias"]
        if pd.isna(flag):
            status, borderline = "n/a", False
        elif flag:
            status, borderline = "pass", any(pd.notna(m[b]) and bool(m[b]) for _, b in criteria)
        else:
            status, borderline = "fail", all(pd.notna(m[b]) and bool(m[b]) for p, b in criteria
                                            if pd.notna(m[p]) and not m[p])
        rows.append(dict(scenario=s, estimator=e, status=status, borderline=borderline))
    return pd.DataFrame(rows).set_index(["scenario", "estimator"])

# %% [markdown]
# **`verdict`** is one estimator's pass/fail over scenarios A and B together, the scenarios §6.9 grades:
# "pass" when both A and B pass, "fail" when either fails, "n/a" when either is missing. " *" is added when
# the verdict could flip, by `cell_status`'s rule: a pass with a borderline cell in A or B, a fail whose
# failing cells are all borderline. Exploration rows carry "(bias only)".

# %%
def verdict(status, est):
    if est in NOT_GRADED:
        return "not graded"
    cells = [status.loc[(s, est)] if (s, est) in status.index else None for s in ("A", "B")]
    if any(c is None or c.status == "n/a" for c in cells):
        word, mark = "n/a", False
    elif all(c.status == "pass" for c in cells):
        word, mark = "pass", any(c.borderline for c in cells)
    else:
        word, mark = "fail", all(c.borderline for c in cells if c.status == "fail")
    if est not in CANDIDATES:
        word += " (bias only)"
    return word + (" *" if mark else "")

# %% [markdown]
# **`scoreboard_table`** is the full §6.13 table (notebook and backup slide): the CarPricing columns, then
# for A, B and C the mean ATE, the mean 95% CI (candidates), raw coverage, SE ratio and `% bias removed`,
# then the C-proxy mean ATE (candidates). The Truth row and the reference rows sit on top.

# %%
SCOREBOARD_STATS = ("ATE", "95% CI", "coverage %", "SE ratio", "% bias removed")


def scoreboard_table(draws, truth_pp=TRUTH_PP):
    m, ci = metrics_table(draws, truth_pp), mean_ci(draws)
    present = set(m.index.get_level_values("estimator"))
    truth = dict(Model="Truth (the experiment)", Library="numpy", Response="gave", Treatment="treatment",
                 Confounders="none (randomized)", Subgroups="none")
    truth.update({f"{s} ATE": _fmt(truth_pp) for s in ("A", "B", "C")}, **{"C-proxy ATE": _fmt(truth_pp)})
    rows = {"Truth": truth}
    for e in [e for e in ESTIMATOR_IDS if e in present]:
        name, library, _ = METHODS[e]
        row = dict(Model=name, Library=library, Response="gave", Treatment="treatment",
                   Confounders=CONFOUNDERS.get(e, _ADJ), Subgroups=SUBGROUPS.get(e, "none"))
        for s in ("A", "B", "C"):
            lo, hi = (ci.loc[(s, e)] if (s, e) in ci.index else (np.nan, np.nan))
            row.update({f"{s} ATE": _fmt(_get(m, s, e, "mean_pp")),
                        f"{s} 95% CI": f"[{_fmt(lo)}, {_fmt(hi)}]" if pd.notna(lo) else "",
                        f"{s} coverage %": _fmt(_get(m, s, e, "coverage_pct"), 1),
                        f"{s} SE ratio": _fmt(_get(m, s, e, "se_ratio")),
                        f"{s} % bias removed": _fmt(_get(m, s, e, "pct_bias_removed"), 1)})
        row["C-proxy ATE"] = _fmt(_get(m, "Cproxy", e, "mean_pp")) if e in CPROXY_ESTIMATORS else ""
        rows[e] = row
    columns = [*truth][:6] + [f"{s} {c}" for s in ("A", "B", "C") for c in SCOREBOARD_STATS] + ["C-proxy ATE"]
    return pd.DataFrame.from_dict(rows, orient="index")[columns].rename_axis("id").fillna("")

# %% [markdown]
# **`scoreboard_compact`** is the slide-7 version (spec §6.13): Model | Library | ATE in A, B and C (with
# the mean CI for candidates) | pass/fail over A and B (`verdict`). The response, treatment and
# confounders go in the slide subtitle, so they are left out here.

# %%
def scoreboard_compact(draws, truth_pp=TRUTH_PP):
    full = scoreboard_table(draws, truth_pp)
    status = cell_status(metrics_table(draws, truth_pp))
    out = full[["Model", "Library"]].copy()
    for s in ("A", "B", "C"):
        ci = full.get(f"{s} 95% CI", pd.Series("", index=full.index)).fillna("")
        out[f"ATE in {s}"] = (full[f"{s} ATE"] + " " + ci).str.strip()
    out["pass/fail"] = [("" if e == "Truth" else verdict(status, e)) for e in full.index]
    return out

# %% [markdown]
# **`goto_table`** is the §6.13 go-to table: for each candidate in A and B, the bias ± MC SE, RMSE, raw
# coverage ± MC SE, SE ratio ± MC SE, pass/fail and the §6.9 score, with "(borderline)" after a borderline
# value. The last column names the candidate's role from `goto`: primary, co-go-to or least bad.

# %%
def goto_table(metrics):
    result = goto(metrics)
    role = {result["primary"]: "primary", result["co"]: "co-go-to", result["fallback"]: "least bad (none passed)"}

    def pm(value, mcse, flag, nd=2):
        if pd.isna(value):
            return ""
        text = f"{_fmt(value, nd)} ± {_fmt(mcse, nd)}" if pd.notna(mcse) else _fmt(value, nd)
        return text + (" (borderline)" if pd.notna(flag) and bool(flag) else "")

    rows = []
    for e in result["scores"]:
        for s in ("A", "B"):
            m = metrics.loc[(s, e)]
            rows.append({"id": e, "scenario": s, "Model": METHODS[e][0],
                         "Bias (pp)": pm(m.bias_pp, m.mcse_bias_pp, m.borderline_bias),
                         "RMSE (pp)": _fmt(m.rmse_pp),
                         "Coverage (%)": pm(m.coverage_pct, m.mcse_cov_pct, m.borderline_cov, 1),
                         "SE ratio": pm(m.se_ratio, m.mcse_seratio, m.borderline_seratio),
                         "Pass": "n/a" if pd.isna(m.pass_all) else ("pass" if m.pass_all else "fail"),
                         "Score (pp)": _fmt(result["scores"][e]), "Go-to": role.get(e, "")})
    return pd.DataFrame(rows).set_index(["id", "scenario"])

# %% [markdown]
# **`cross_package_table`** compares the EconML and CausalML versions of the same learner (spec §6.5),
# descriptively: E7 versus E11 (X-learners) and E9 versus E12 (R-learners), per scenario, on the draws where
# both have an estimate. Columns: the two means, their difference (EconML minus CausalML) and the mean
# absolute per-draw difference, all in pp, plus what differs between the two calls (spec §6.6).

# %%
CROSS_PACKAGE_PAIRS = {
    ("E7", "E11"): "propensity: EconML fits it in-sample, CausalML gets the shared cross-fitted one",
    ("E9", "E12"): "final stage: linear CATE (EconML) vs LightGBM CATE (CausalML); outcome folds: shared "
                   "StratifiedKFold vs CausalML's own KFold",
}


def cross_package_table(draws):
    d = draws[draws.scenario.isin(["A", "B", "C"])]
    wide = d.pivot_table(index=["scenario", "draw"], columns="estimator", values="estimate_pp", aggfunc="first")
    rows = []
    for s in [s for s in ("A", "B", "C") if s in wide.index.get_level_values("scenario")]:
        w = wide.loc[s]
        for (econml, causalml), differs in CROSS_PACKAGE_PAIRS.items():
            if econml not in w or causalml not in w:
                continue
            pair = w[[econml, causalml]].dropna()
            gap = pair[econml] - pair[causalml]
            rows.append({"scenario": s, "pair": f"{econml} vs {causalml}", "draws": len(pair),
                         "EconML mean (pp)": _fmt(pair[econml].mean()),
                         "CausalML mean (pp)": _fmt(pair[causalml].mean()),
                         "Difference (pp)": _fmt(gap.mean()), "Mean |draw difference| (pp)": _fmt(gap.abs().mean()),
                         "What differs": differs})
    return pd.DataFrame(rows).set_index(["scenario", "pair"]) if rows else pd.DataFrame()

# %% [markdown]
# **`bias_removed_check`** tests the course's claim that quintile stratification removes about 90% of the
# bias (spec §6.8), from E2's `% bias removed` in A and B. Its MC SE is 100 × MC SE of the bias / |naive
# bias| (the naive mean's own MC error is left out). The claim is "consistent" when the value is within
# 2 MC SEs of 90%, and otherwise "below" or "above".

# %%
def bias_removed_check(metrics, estimator="E2", claim_pct=90.0, scenarios=("A", "B")):
    rows = []
    for s in scenarios:
        pct = _get(metrics, s, estimator, "pct_bias_removed")
        mcse = 100 * _get(metrics, s, estimator, "mcse_bias_pp") / abs(_get(metrics, s, "R0", "bias_pp"))
        if not (np.isfinite(pct) and np.isfinite(mcse)):
            word = "n/a"
        elif abs(pct - claim_pct) <= 2 * mcse:
            word = "consistent"
        else:
            word = "below" if pct < claim_pct else "above"
        rows.append(dict(scenario=s, pct_bias_removed=pct, mcse_pct=mcse, verdict=word))
    return pd.DataFrame(rows).set_index("scenario")

# %% [markdown]
# **`scoreboard_keys`** lists the slide-7 numbers for `record_key` (spec §12.6): `ate_<scen>_<id>_pp` for
# every estimator and `ci_lo_<scen>_<id>_pp` and `ci_hi_<scen>_<id>_pp` for the candidates. Scenario and ID are
# lowercase (`cproxy` for C-proxy). The other numbers in the tables have C10's keys (`metrics_keys`): bias,
# its MC SE, RMSE, coverage, SE ratio, their MC SEs, the §6.9 score and `pct_bias_removed_<scen>_<id>_pct`
# for every cell, the two E2 values of the ~90% check among them.

# %%
def scoreboard_keys(draws, truth_pp=TRUTH_PP):
    m, ci = metrics_table(draws, truth_pp), mean_ci(draws)
    keys = [(f"ate_{s.lower()}_{e.lower()}_pp", float(v), "pp") for (s, e), v in m.mean_pp.items() if pd.notna(v)]
    for (s, e), (lo, hi) in ci.iterrows():
        keys += [(f"ci_lo_{s.lower()}_{e.lower()}_pp", float(lo), "pp"),
                 (f"ci_hi_{s.lower()}_{e.lower()}_pp", float(hi), "pp")]
    return keys


__all__ += ["METHODS", "FAMILIES", "NOT_GRADED", "CONFOUNDERS", "SUBGROUPS", "CROSS_PACKAGE_PAIRS", "SCOREBOARD_STATS",
            "mean_ci", "cell_status", "verdict", "scoreboard_table", "scoreboard_compact", "goto_table",
            "cross_package_table", "bias_removed_check", "scoreboard_keys"]

# %% [markdown]
# ## Failure annotations [D4b] (spec §6.3, §6.13)
# Each failing cell is labelled with the Week 7 breakdown item its scenario stresses: §6.3's course failure
# names [W6, W7]. The labels come from the design; which cells fail, and on what, comes from the draws.
# `BREAKDOWN` holds the labels; C-proxy shares C's, since keeping `dormant` only coarsens the hidden variable.

# %%
BREAKDOWN = {
    "A": "positivity; propensity score sensitivity",
    "B": "model misspecification; realizability (\"incorrect functional form\")",
    "C": "unmeasured confounding; conditional exchangeability (\"wrong set of variables\")",
    "Cproxy": "unmeasured confounding, with a coarse proxy (\"wrong set of variables\")",
}

# %% [markdown]
# **`_what_failed`** writes one failing cell's "What failed" entry: the criteria it fails and their values. Bias is
# in pp against the ±`TIE_BAND_PP` band, coverage in % against 90%, the SE ratio against [0.9, 1.6] (§6.9).
# " (borderline)" is added when the fail could flip within 2 MC SEs (`cell_status`).

# %%
def _what_failed(m, borderline=False):
    out = []
    if pd.notna(m.pass_bias) and not m.pass_bias:
        out.append(f"bias {m.bias_pp:+.2f} pp")
    if pd.notna(m.pass_cov) and not m.pass_cov:
        out.append(f"coverage {m.coverage_pct:.0f}%")
    if pd.notna(m.pass_seratio) and not m.pass_seratio:
        out.append(f"SE ratio {m.se_ratio:.2f}")
    return "; ".join(out) + (" (borderline)" if borderline and out else "")

# %% [markdown]
# **`failure_annotations`** lists every graded cell that fails (`cell_status`), with what failed (`_what_failed`)
# and the Week 7 breakdown item its scenario stresses (spec §6.13).

# %%
def failure_annotations(metrics):
    status = cell_status(metrics)
    rows = [{"scenario": s, "id": e, "Model": METHODS[e][0],
             "What failed": _what_failed(metrics.loc[(s, e)], st.borderline),
             "Week 7 breakdown item": BREAKDOWN.get(s, "")}
            for (s, e), st in status.iterrows() if st.status == "fail"]
    columns = ["scenario", "id", "Model", "What failed", "Week 7 breakdown item"]
    return pd.DataFrame(rows, columns=columns).set_index(["scenario", "id"])

# %% [markdown]
# **`cproxy_bias_removed`** is the share of C's bias that keeping `dormant` removes, for each estimator that fails
# on bias in C and has a C-proxy cell: 100 × (1 − |C-proxy bias| / |C bias|). Where C's bias is inside the band
# there is no bias to remove, so no value is given. It is not `pct_bias_removed`, which is
# measured against the naive estimate. `failure_keys` records it for `record_key` (spec §12.6) as
# `pct_c_bias_removed_cproxy_<id>_pct`, so the slide-8 and slide-9 sentence has a key.

# %%
def cproxy_bias_removed(metrics):
    scenarios = set(metrics.index.get_level_values("scenario"))
    if not {"C", "Cproxy"} <= scenarios:
        return pd.Series(dtype=float)
    c, p = metrics.xs("C", level="scenario"), metrics.xs("Cproxy", level="scenario").bias_pp
    failed = c.index[c.pass_bias.notna() & ~c.pass_bias.astype(bool)]
    ids = [e for e in p.index if e in failed and pd.notna(p[e])]
    return pd.Series({e: 100 * (1 - abs(p[e]) / abs(c.bias_pp[e])) for e in ids}, dtype=float)

# %% [markdown]
# **`failure_keys`** turns `cproxy_bias_removed` into `record_key` rows, one `pct_c_bias_removed_cproxy_<id>_pct` each.

# %%
def failure_keys(metrics):
    return [(f"pct_c_bias_removed_cproxy_{e.lower()}_pct", float(v), "pct")
            for e, v in cproxy_bias_removed(metrics).items()]

# %% [markdown]
# **`_range`** writes the "… to …" range in a `failure_summary` sentence: the lowest and the highest value, each
# with its id.

# %%
def _range(values, nd=2, sign="+"):
    lo, hi = values.idxmin(), values.idxmax()
    return f"{values[lo]:{sign}.{nd}f} pp ({lo}) to {values[hi]:{sign}.{nd}f} pp ({hi})"

# %% [markdown]
# **`failure_summary`** writes one sentence per scenario from the same cells: how many graded methods fail and
# on what, which of them are borderline, the range of the failing biases, and, for C-proxy, how much of C's bias
# the proxy removes (`cproxy_bias_removed`). In a scenario where every method passes, it names the largest
# |bias| and says when that cell is borderline. Only the candidates have CIs (§6.7), so the coverage clause
# names them when other methods also fail.

# %%
def failure_summary(metrics):
    status, lines = cell_status(metrics), []
    for s in [s for s in ("A", "B", "C", "Cproxy") if s in metrics.index.get_level_values("scenario")]:
        st = status.xs(s, level="scenario")
        graded = st[st.status.isin(["pass", "fail"])]
        failed = graded.index[graded.status == "fail"].tolist()
        name = "C-proxy" if s == "Cproxy" else s
        label = BREAKDOWN[s].split(";")[0].split(",")[0]
        if not failed:
            worst = metrics.xs(s, level="scenario").loc[graded.index, "bias_pp"].abs()
            near = ", borderline" if st.loc[worst.idxmax(), "borderline"] else ""
            lines.append(f"{name} ({label}): all {len(graded)} graded methods pass; the largest |bias| is "
                         f"{worst.max():.2f} pp ({worst.idxmax()}{near}), inside the ±{TIE_BAND_PP:.2f} pp band.")
            continue
        m = metrics.xs(s, level="scenario").loc[failed]
        on_bias = int((~m.pass_bias.astype(bool)).sum())
        how = "all on bias" if on_bias == len(failed) else f"{on_bias} of them on bias"
        near = [e for e in failed if st.loc[e, "borderline"]]
        near = f" ({', '.join(near)} borderline)" if near else ""
        text = (f"{name} ({label}): {len(failed)} of {len(graded)} graded methods fail{near}, {how}, "
                f"from {_range(m.bias_pp)}")
        cov = m.coverage_pct.dropna()
        if len(cov):
            whose = "their" if len(cov) == len(failed) else f"the {len(cov)} candidates'"
            text += f"; {whose} 95% CIs cover the truth in {cov.min():.0f}% to {cov.max():.0f}% of draws"
        removed = cproxy_bias_removed(metrics).reindex(failed).dropna() if s == "Cproxy" else pd.Series(dtype=float)
        if len(removed):
            text += f". Keeping `dormant` removes {removed.min():.0f}% to {removed.max():.0f}% of C's bias, not all of it"
        lines.append(text + ".")
    return lines


__all__ += ["BREAKDOWN", "failure_annotations", "cproxy_bias_removed", "failure_keys", "failure_summary"]

# %% [markdown]
# ## Interaction screen [A2] (spec §4.2) and power [A4] (spec §4.4)
# Shared with §8: `interaction_screen` returns the step-1 table and the joint HC2 F-test p-value;
# `mde_pp` and `n_per_arm` are the hand power formulas.
#
# **`centred_covariates`** builds the §4.2 design: `gave`, `treatment` and each covariate centred at its
# complete-case mean (Lin 2013), as float64 columns named `<covariate>_c`.

# %%
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests


def centred_covariates(cc, covariates=CORE_COVARIATES):
    design = cc[["gave", "treatment"]].astype(float).reset_index(drop=True)
    for c in covariates:
        x = cc[c].to_numpy(dtype=float)
        design[f"{c}_c"] = x - x.mean()
    return design

# %% [markdown]
# **`interaction_screen`** is step 1 of §4.2: `gave ~ treatment * Xc` with HC2 standard errors. It returns
# one row per covariate (the interaction coefficient in pp per unit of the covariate, its HC2 p-value and
# its Holm-adjusted p-value across the interactions) and the p-value of the joint HC2 F-test that every
# interaction is zero. §8 reuses it; `with_features(cc)` with `FEATURES` gives the log-feature version.

# %%
def interaction_screen(cc, covariates=CORE_COVARIATES):
    design = centred_covariates(cc, covariates)
    terms = [f"treatment:{c}_c" for c in covariates]
    fit = smf.ols(f"gave ~ treatment * ({' + '.join(f'{c}_c' for c in covariates)})", design).fit(cov_type="HC2")
    table = pd.DataFrame({"coef_pp": 100 * fit.params[terms].to_numpy(), "p_hc2": fit.pvalues[terms].to_numpy()},
                         index=pd.Index(list(covariates), name="interaction with treatment"))
    table["p_holm"] = multipletests(table.p_hc2, method="holm")[1]
    joint_p = float(fit.f_test(", ".join(f"{t} = 0" for t in terms)).pvalue)
    return table, joint_p

# %% [markdown]
# **`_cell_rates`** turns a scalar giving rate into two equal arms and passes a sequence of cell rates
# through; `mde_pp` and `n_per_arm` use it.

# %%
def _cell_rates(p):
    p = np.atleast_1d(np.asarray(p, dtype=float))
    return np.repeat(p, 2) if p.size == 1 else p

# %% [markdown]
# **`mde_pp`** is the course's hand formula for the minimum detectable effect [W2]: MDE = (z_{1−α/2} +
# z_power) × SE, which is (1.96 + 0.84) × SE at the defaults. SE is the standard error of a difference of
# proportions, sqrt(Σ p(1 − p) / n) over the compared cells. A scalar `p` and `n_per_arm` mean two equal
# arms; sequences give one rate and one size per cell (four cells for the red/blue interaction, which is a
# difference of two differences).

# %%
from scipy.stats import norm


def mde_pp(p, n_per_arm, alpha=0.05, power=0.80):
    p = _cell_rates(p)
    n = np.broadcast_to(np.asarray(n_per_arm, dtype=float), p.shape)
    return float(100 * (norm.ppf(1 - alpha / 2) + norm.ppf(power)) * np.sqrt(np.sum(p * (1 - p) / n)))

# %% [markdown]
# **`n_per_arm`** inverts `mde_pp`: the size of each arm (or cell, all equal) needed to detect `effect_pp`,
# rounded up.

# %%
def n_per_arm(p, effect_pp, alpha=0.05, power=0.80):
    p = _cell_rates(p)
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return int(np.ceil(np.sum(p * (1 - p)) * (100 * z / effect_pp) ** 2))


__all__ += ["centred_covariates", "interaction_screen", "mde_pp", "n_per_arm"]
