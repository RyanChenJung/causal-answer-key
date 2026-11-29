"""Benchmark loop (spec §6.4, §6.12, §12.5, §12.8; ticket C7).

The real loop runs here on a few units with two fast estimators (E6, and E8 for the C-proxy unit), in a
temporary folder under results/dev/, so the tests never touch results/benchmark_draws.csv."""
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from answerkey import toolkit
from answerkey.toolkit import (BENCHMARK_DRAWS, CPROXY_ESTIMATORS, DIAGNOSTICS_DRAWS, ESTIMATOR_IDS, RESULTS_DIR,
                               RUN_LOG, benchmark_units, complete_units, load_benchmark, recheck_cache,
                               run_benchmark, run_unit, unit_estimators)

UNITS = [("A", 0), ("A", 1), ("Cproxy", 0), ("B", 0)]
FAST = ["E6", "E8"]
SPEC_DRAW_COLUMNS = ["scenario", "draw", "draw_seed", "estimator", "estimate_pp", "ci_lo_pp", "ci_hi_pp", "se_pp",
                     "n_kept", "n_treated", "runtime_s", "git_hash"]
SPEC_DIAG_COLUMNS = ["scenario", "draw", "share_ps_outside", "max_abs_smd_ipw", "ps_auc_cv", "brier_ratio_cv"]


@pytest.fixture(scope="module")
def folder():
    (RESULTS_DIR / "dev").mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(dir=RESULTS_DIR / "dev", prefix="test_loop_")).resolve()
    yield path
    assert path.parent == (RESULTS_DIR / "dev").resolve()
    shutil.rmtree(path)


def paths_in(folder):
    return {name: folder / name for name in (BENCHMARK_DRAWS, DIAGNOSTICS_DRAWS, RUN_LOG)}


@pytest.fixture(scope="module")
def run(folder):
    """One real parallel run; returns (paths, units computed)."""
    paths = paths_in(folder)
    return paths, run_benchmark("dev", n_workers=2, units=UNITS, estimators=FAST, paths=paths)


def test_units_per_mode_follow_the_spec():
    dev, full = benchmark_units("dev"), benchmark_units("full")
    assert dev == [(s, d) for s in ("A", "B", "C", "Cproxy") for d in (0, 1, 2)]
    assert len(full) == 201 and full[-1] == ("RCT", 0) and len(set(full)) == 201
    assert sum(s == "Cproxy" for s, _ in full) == 50
    assert len(unit_estimators("A")) == len(unit_estimators("RCT")) == 16
    assert list(unit_estimators("Cproxy")) == ["E1", "E8", "E9", "E10"]


def test_a_run_writes_whole_units_with_the_spec_columns(run):
    paths, computed = run
    assert sorted(computed) == sorted(UNITS)
    draws = pd.read_csv(paths[BENCHMARK_DRAWS])
    assert list(draws.columns) == SPEC_DRAW_COLUMNS
    rows = draws.groupby(["scenario", "draw"]).estimator.apply(sorted).to_dict()
    assert rows == {("A", 0): FAST, ("A", 1): FAST, ("B", 0): FAST, ("Cproxy", 0): ["E8"]}
    assert not draws.duplicated(["scenario", "draw", "estimator"]).any()
    assert (draws.n_kept > draws.n_treated).all() and (draws.runtime_s > 0).all()
    assert draws.git_hash.nunique() == 1 and len(draws.git_hash[0].split("-")[0]) == 40
    diags = pd.read_csv(paths[DIAGNOSTICS_DRAWS])
    assert list(diags.columns) == SPEC_DIAG_COLUMNS
    assert sorted(zip(diags.scenario, diags.draw)) == [("A", 0), ("A", 1), ("B", 0)]  # none for C-proxy


def test_the_run_log_has_the_spec_fields_and_no_host_name(run):
    paths, _ = run
    log = json.loads(paths[RUN_LOG].read_text())
    assert {"git_hash", "packages", "machine", "n_workers", "start", "end", "runtime_min"} <= set(log)
    assert log["n_workers"] == 2 and log["packages"]["econml"] == "0.17.1"
    assert __import__("platform").node() not in log["machine"]


def test_resume_recomputes_only_partial_units(run):
    paths, _ = run
    draws = pd.read_csv(paths[BENCHMARK_DRAWS])
    full_before = draws.copy()
    a1_e6 = (draws.scenario == "A") & (draws.draw == 1) & (draws.estimator == "E6")
    draws[~a1_e6].to_csv(paths[BENCHMARK_DRAWS], index=False)  # A1 lost one row
    diags = pd.read_csv(paths[DIAGNOSTICS_DRAWS])
    diags[~((diags.scenario == "B") & (diags.draw == 0))].to_csv(paths[DIAGNOSTICS_DRAWS], index=False)  # B0 lost its diagnostics
    computed = run_benchmark("dev", n_workers=2, units=UNITS, estimators=FAST, paths=paths)
    assert sorted(computed) == [("A", 1), ("B", 0)]
    after = pd.read_csv(paths[BENCHMARK_DRAWS])
    assert not after.duplicated(["scenario", "draw", "estimator"]).any() and len(after) == len(full_before)
    key = ["scenario", "draw", "estimator"]
    merged = full_before.merge(after, on=key, suffixes=("_old", "_new"))
    assert np.allclose(merged.estimate_pp_old, merged.estimate_pp_new, rtol=0, atol=1e-12)
    assert len(json.loads(paths[RUN_LOG].read_text())["earlier_runs"]) >= 1
    assert run_benchmark("dev", n_workers=2, units=UNITS, estimators=FAST, paths=paths) == []


def test_complete_units_needs_every_row_and_the_diagnostics_row():
    draws = pd.DataFrame({"scenario": ["A", "A", "Cproxy"], "draw": [0, 0, 0], "estimator": ["E6", "E8", "E8"]})
    diags = pd.DataFrame({"scenario": ["A"], "draw": [0]})
    done, kept, _ = complete_units(draws, diags, lambda s: ["E8"] if s == "Cproxy" else ["E6", "E8"])
    assert done == {("A", 0), ("Cproxy", 0)} and len(kept) == 3
    done, kept, kept_diags = complete_units(draws, diags.iloc[:0], lambda s: ["E8"] if s == "Cproxy" else FAST)
    assert done == {("Cproxy", 0)} and len(kept) == 1 and len(kept_diags) == 0
    done, *_ = complete_units(draws.iloc[:1], diags, lambda s: FAST)
    assert done == set()


def test_full_mode_refuses_a_partial_estimator_set(folder):
    with pytest.raises(RuntimeError):
        run_benchmark("full", units=[("A", 0)], estimators=FAST, paths=paths_in(folder / "unused"))
    with pytest.raises(ValueError):
        run_benchmark("cache")


def test_thread_variables_are_set_before_workers_start(folder, monkeypatch):
    seen = {}

    class FakeParallel:
        def __init__(self, **kwargs):
            seen["kwargs"] = kwargs
            seen["env"] = {v: toolkit.os.environ.get(v) for v in toolkit.THREAD_VARIABLES}

        def __call__(self, tasks):
            return iter([])

    for v in toolkit.THREAD_VARIABLES:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(toolkit, "Parallel", FakeParallel)
    (folder / "env").mkdir(exist_ok=True)
    run_benchmark("dev", n_workers=3, units=[("A", 0)], estimators=FAST, paths=paths_in(folder / "env"))
    assert seen["env"] == {v: "1" for v in toolkit.THREAD_VARIABLES}
    assert seen["kwargs"]["backend"] == "loky" and seen["kwargs"]["n_jobs"] == 3


def test_one_shared_propensity_feeds_every_estimator_and_the_diagnostics(monkeypatch):
    calls, seen = [], []

    def fake_propensity(X, T, draw_seed):
        calls.append(draw_seed)
        return np.full(len(T), 0.5)

    def fake_estimator(data, adj, draw_seed, *, p_true=None, e_hat=None):
        seen.append(e_hat)
        return toolkit.ci_row(0.0)

    def fake_diagnostics(data, adj, e_hat, draw_seed):
        seen.append(e_hat)
        return dict(share_ps_outside=0.0, max_abs_smd_ipw=0.0, ps_auc_cv=0.5, brier_ratio_cv=1.0)

    monkeypatch.setattr(toolkit, "shared_propensity", fake_propensity)
    monkeypatch.setattr(toolkit, "draw_diagnostics", fake_diagnostics)
    monkeypatch.setitem(toolkit.ESTIMATORS, "E6", fake_estimator)
    monkeypatch.setitem(toolkit.ESTIMATORS, "E8", fake_estimator)
    rows, diag = run_unit("A", 0, FAST, "abc")
    assert len(calls) == 1 and len(seen) == 3 and all(e is seen[0] for e in seen)
    assert [r["estimator"] for r in rows] == FAST and diag["scenario"] == "A"


def test_rct_unit_uses_the_complete_cases_and_the_spec_seed(monkeypatch):
    got = {}

    def fake_estimator(data, adj, draw_seed, *, p_true=None, e_hat=None):
        got.update(n=len(data), adj=list(adj), seed=draw_seed, p=np.unique(p_true))
        return toolkit.ci_row(0.0)

    monkeypatch.setitem(toolkit.ESTIMATORS, "E6", fake_estimator)
    rows, diag = run_unit("RCT", 0, ["E6"], "abc")
    assert got["n"] == 48_899 and got["adj"] == toolkit.FEATURES and got["seed"] == 20261208
    assert np.allclose(got["p"], [2 / 3]) and diag is None and rows[0]["draw_seed"] == 20261208


def test_recheck_passes_on_its_own_cache_and_fails_on_a_changed_value(run, capsys):
    paths, _ = run
    recheck_cache(paths[BENCHMARK_DRAWS], draws=(0, 1))
    draws = pd.read_csv(paths[BENCHMARK_DRAWS])
    target = (draws.scenario == "A") & (draws.draw == 1) & (draws.estimator == "E8")
    for column, nudge, fails in [("estimate_pp", 1e-12, False), ("estimate_pp", 1e-6, True),
                                 ("ci_hi_pp", 1e-6, True), ("ci_lo_pp", np.nan, True)]:
        changed = draws.copy()
        changed.loc[target, column] = changed.loc[target, column] + nudge
        bad = paths[BENCHMARK_DRAWS].with_name("changed.csv")
        changed.to_csv(bad, index=False)
        if fails:
            with pytest.raises(AssertionError, match=column):
                recheck_cache(bad, draws=(0, 1))
        else:
            recheck_cache(bad, draws=(0, 1))


def test_recheck_reads_blank_cis_as_nan(run):
    """E6 has no CI: its blank CSV cells must compare equal (equal_nan=True), not fail."""
    paths, _ = run
    draws = pd.read_csv(paths[BENCHMARK_DRAWS])
    assert draws.loc[draws.estimator == "E6", ["ci_lo_pp", "ci_hi_pp"]].isna().all().all()
    recheck_cache(paths[BENCHMARK_DRAWS], draws=(0,))


def test_cache_mode_prints_the_load_message(run, capsys):
    paths, _ = run
    table = load_benchmark(paths[BENCHMARK_DRAWS], estimators=FAST)
    out = capsys.readouterr().out
    assert out.startswith("loaded 4/200 units generated by this code at commit ")
    assert "runtime" in out and len(table) == 7


def test_these_tests_never_create_the_production_cache():
    assert not (RESULTS_DIR / BENCHMARK_DRAWS).exists()
    assert CPROXY_ESTIMATORS == ("E1", "E8", "E9", "E10") and len(ESTIMATOR_IDS) == 16
