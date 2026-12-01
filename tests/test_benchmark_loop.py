"""Benchmark loop (spec §6.4, §6.12, §12.5, §12.8; ticket C7).

The real loop runs here on a few units with two fast estimators (E6, and E8 for the C-proxy unit), in a
temporary folder under results/dev/, so the tests never touch results/benchmark_draws.csv (checked below:
once the production run is committed that file exists, and it must come out of the tests unchanged)."""
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from answerkey import toolkit
from answerkey.toolkit import (BENCHMARK_DRAWS, CPROXY_ESTIMATORS, DIAGNOSTIC_COLUMNS, DIAGNOSTICS_DRAWS,
                               DRAW_COLUMNS, ESTIMATOR_IDS, RESULTS_DIR, RUN_LOG, benchmark_units,
                               complete_units, load_benchmark, load_data, load_draw, recheck_cache, run_benchmark,
                               run_unit, unit_estimators)

UNITS = [("A", 0), ("A", 1), ("A", 2), ("Cproxy", 0), ("B", 0)]
FAST = ["E6", "E8"]
SPEC_DRAW_COLUMNS = ["scenario", "draw", "draw_seed", "estimator", "estimate_pp", "ci_lo_pp", "ci_hi_pp", "se_pp",
                     "n_kept", "n_treated", "runtime_s", "git_hash"]
SPEC_DIAG_COLUMNS = ["scenario", "draw", "share_ps_outside", "max_abs_smd_ipw", "ps_auc_cv", "brier_ratio_cv"]


def _production_cache_state():
    path = RESULTS_DIR / BENCHMARK_DRAWS
    return (path.stat().st_size, path.stat().st_mtime_ns) if path.exists() else None


@pytest.fixture(scope="module", autouse=True)
def production_cache_untouched():
    before = _production_cache_state()
    yield
    assert _production_cache_state() == before, "the tests changed results/benchmark_draws.csv"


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
    assert rows == {("A", 0): FAST, ("A", 1): FAST, ("A", 2): FAST, ("B", 0): FAST, ("Cproxy", 0): ["E8"]}
    assert not draws.duplicated(["scenario", "draw", "estimator"]).any()
    assert (draws.n_kept > draws.n_treated).all() and (draws.runtime_s > 0).all()
    assert draws.git_hash.nunique() == 1 and len(draws.git_hash[0].split("-")[0]) == 40
    diags = pd.read_csv(paths[DIAGNOSTICS_DRAWS])
    assert list(diags.columns) == SPEC_DIAG_COLUMNS
    assert sorted(zip(diags.scenario, diags.draw)) == [("A", 0), ("A", 1), ("A", 2), ("B", 0)]  # none for C-proxy


def spec_draw_seed(scenario, d):
    """§6.4, transcribed: child (A, B, C) x 50 + d of SeedSequence(20261208).spawn(160); C-proxy uses C's."""
    child = np.random.SeedSequence(20261208).spawn(160)[{"A": 0, "B": 1, "C": 2, "Cproxy": 2}[scenario] * 50 + d]
    return int(child.generate_state(1)[0] % 2**31)


def test_each_unit_has_its_spec_seed_and_its_draw(run):
    paths, _ = run
    draws = pd.read_csv(paths[BENCHMARK_DRAWS])
    df = load_data(verbose=False)
    for (s, d), rows in draws.groupby(["scenario", "draw"]):
        data, _, _ = load_draw(df, s, d)
        assert (rows.draw_seed == spec_draw_seed(s, d)).all(), (s, d)
        assert (rows.n_kept == len(data)).all() and (rows.n_treated == data.treatment.sum()).all(), (s, d)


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
    log = json.loads(paths[RUN_LOG].read_text())
    assert len(log["earlier_runs"]) >= 1
    assert run_benchmark("dev", n_workers=2, units=UNITS, estimators=FAST, paths=paths) == []
    assert json.loads(paths[RUN_LOG].read_text()) == log, "a run that computed nothing must not log"


def test_complete_units_needs_every_row_and_the_diagnostics_row():
    draws = pd.DataFrame({"scenario": ["A", "A", "Cproxy"], "draw": [0, 0, 0], "estimator": ["E6", "E8", "E8"]})
    diags = pd.DataFrame({"scenario": ["A"], "draw": [0]})
    done, kept, _ = complete_units(draws, diags, lambda s: ["E8"] if s == "Cproxy" else ["E6", "E8"])
    assert done == {("A", 0), ("Cproxy", 0)} and len(kept) == 3
    done, kept, kept_diags = complete_units(draws, diags.iloc[:0], lambda s: ["E8"] if s == "Cproxy" else FAST)
    assert done == {("Cproxy", 0)} and len(kept) == 1 and len(kept_diags) == 0
    done, *_ = complete_units(draws.iloc[:1], diags, lambda s: FAST)
    assert done == set()


def _write(path, text):
    path.write_text(text)
    return path


def test_read_survives_what_a_stop_leaves_behind(folder):
    header = ",".join(DRAW_COLUMNS) + "\n"
    row = "A,0,7,E6,0.3,,,,100,60,1.0,abc\n"
    assert toolkit._read(_write(folder / "empty.csv", ""), DRAW_COLUMNS).empty  # 0-byte file
    torn = toolkit._read(_write(folder / "torn.csv", header + row + "A,0,7,E8,0."), DRAW_COLUMNS)
    assert len(torn) == 1 and torn.estimator.tolist() == ["E6"]  # the cut last line is dropped
    early = toolkit._read(_write(folder / "early.csv", header + row + "A"), DRAW_COLUMNS)
    assert len(early) == 1
    bad = toolkit._read(_write(folder / "bad.csv", header + row + "A,x,7,E8,0.4,,,,100,60,1.0,abc\n"),
                        DRAW_COLUMNS)
    assert np.isnan(bad.draw.iloc[1])
    done, kept, _ = complete_units(bad, None, lambda s: ["E6"])
    assert done == {("A", 0)} and len(kept) == 1  # the row whose draw does not parse belongs to no unit


def test_a_unit_with_a_missing_value_is_partial():
    draws = pd.DataFrame({"scenario": ["A", "A"], "draw": [0, 0], "estimator": ["E6", "E8"],
                          "estimate_pp": [0.3, np.nan], "ci_lo_pp": [np.nan, np.nan]})
    done, kept, _ = complete_units(draws, None, lambda s: FAST)
    assert done == set() and kept.empty
    draws.loc[1, "estimate_pp"] = 0.4  # a blank CI is allowed
    assert complete_units(draws, None, lambda s: FAST)[0] == {("A", 0)}


def test_dev_mode_counts_only_rows_of_the_current_code():
    draws = pd.DataFrame({"scenario": ["A", "A"], "draw": [0, 0], "estimator": FAST, "git_hash": ["old", "old"]})
    assert complete_units(draws, None, lambda s: FAST)[0] == {("A", 0)}
    done, kept, _ = complete_units(draws, None, lambda s: FAST, code_hash="new")
    assert done == set() and kept.empty
    assert complete_units(draws, None, lambda s: FAST, code_hash="old")[0] == {("A", 0)}


def test_a_dev_rerun_after_a_code_change_recomputes(run, folder, monkeypatch):
    paths, _ = run
    (folder / "rehash").mkdir(exist_ok=True)
    copied = paths_in(folder / "rehash")
    for name in (BENCHMARK_DRAWS, DIAGNOSTICS_DRAWS):
        shutil.copy(paths[name], copied[name])
    monkeypatch.setattr(toolkit, "git_hash", lambda: "f" * 40)
    assert run_benchmark("dev", n_workers=1, units=[("A", 0)], estimators=FAST, paths=copied) == [("A", 0)]
    after = pd.read_csv(copied[BENCHMARK_DRAWS])
    assert set(after.git_hash) == {"f" * 40} and len(after) == 2  # the old code's rows are gone


def test_the_dirty_hash_changes_with_the_edit(monkeypatch):
    outputs = {"rev-parse": "a" * 40 + "\n", "diff": "one edit"}
    monkeypatch.setattr(toolkit.subprocess, "run",
                        lambda args, **kw: type("R", (), {"stdout": outputs[args[1]]})())
    first = toolkit.git_hash()
    outputs["diff"] = "another edit"
    assert first.startswith("a" * 40 + "-dirty-") and toolkit.git_hash() != first
    outputs["diff"] = ""
    assert toolkit.git_hash() == "a" * 40


def test_a_stop_during_the_rewrite_leaves_the_cache_whole(folder, monkeypatch):
    """The rewrite goes through a temporary file; if the swap never happens, the old file is untouched."""
    paths = paths_in(folder / "rewrite")
    (folder / "rewrite").mkdir(exist_ok=True)
    rows = pd.DataFrame([dict(scenario="A", draw=0, draw_seed=7, estimator=e, estimate_pp=0.3, ci_lo_pp=np.nan,
                              ci_hi_pp=np.nan, se_pp=np.nan, n_kept=100, n_treated=60, runtime_s=1.0,
                              git_hash="abc") for e in FAST])
    rows.to_csv(paths[BENCHMARK_DRAWS], index=False)
    pd.DataFrame(columns=DIAGNOSTIC_COLUMNS).to_csv(paths[DIAGNOSTICS_DRAWS], index=False)
    before = paths[BENCHMARK_DRAWS].read_bytes()

    def stopped(src, dst):
        raise KeyboardInterrupt

    monkeypatch.setattr(toolkit.os, "replace", stopped)
    with pytest.raises(KeyboardInterrupt):
        run_benchmark("dev", n_workers=1, units=[("A", 0)], estimators=FAST, paths=paths)
    assert paths[BENCHMARK_DRAWS].read_bytes() == before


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


def test_each_estimator_gets_its_own_copy_of_the_rows(monkeypatch):
    """DoWhy's PS estimators add a propensity_score column and reuse it if present (review on #70)."""
    seen = []

    def writer(data, adj, draw_seed, *, p_true=None, e_hat=None):
        data["propensity_score"] = 0.5
        return toolkit.ci_row(0.0)

    def reader(data, adj, draw_seed, *, p_true=None, e_hat=None):
        seen.append("propensity_score" in data)
        return toolkit.ci_row(0.0)

    def diagnostics(data, adj, e_hat, draw_seed):
        seen.append("propensity_score" in data)
        return dict(share_ps_outside=0.0, max_abs_smd_ipw=0.0, ps_auc_cv=0.5, brier_ratio_cv=1.0)

    monkeypatch.setattr(toolkit, "draw_diagnostics", diagnostics)
    monkeypatch.setitem(toolkit.ESTIMATORS, "E6", writer)
    monkeypatch.setitem(toolkit.ESTIMATORS, "E8", reader)
    run_unit("A", 0, FAST, "abc")
    assert seen == [False, False]


SPEC_ADJUSTMENT = {"A": ["log_hpa", "log_freq", "years", "mrm2", "dormant", "female", "couple", "red0"],
                   "C": ["log_hpa", "log_freq", "years", "female", "couple", "red0"],
                   "Cproxy": ["log_hpa", "log_freq", "years", "dormant", "female", "couple", "red0"]}


@pytest.mark.parametrize("scenario", ["A", "C", "Cproxy"])
def test_each_unit_passes_its_spec_adjustment_set(monkeypatch, scenario):
    got = {}

    def propensity_recorder(X, T, seed):
        got["ps_width"] = X.shape[1]
        return np.full(len(T), 0.5)

    monkeypatch.setattr(toolkit, "shared_propensity", propensity_recorder)

    def recorder(data, adj, draw_seed, *, p_true=None, e_hat=None):
        got["adj"] = list(adj)
        return toolkit.ci_row(0.0)

    monkeypatch.setitem(toolkit.ESTIMATORS, "E8", recorder)
    monkeypatch.setattr(toolkit, "draw_diagnostics", lambda *a: dict(
        share_ps_outside=0.0, max_abs_smd_ipw=0.0, ps_auc_cv=0.5, brier_ratio_cv=1.0))
    run_unit(scenario, 0, ["E8"], "abc")
    assert sorted(got["adj"]) == sorted(SPEC_ADJUSTMENT[scenario])
    assert got["ps_width"] == len(SPEC_ADJUSTMENT[scenario])  # the shared propensity uses the same set


def test_an_estimator_without_an_estimate_stops_the_run(monkeypatch):
    monkeypatch.setitem(toolkit.ESTIMATORS, "E6", lambda *a, **k: toolkit.ci_row(np.nan))
    with pytest.raises(ValueError, match=r"E6 returned no estimate for unit \(A, 0\)"):
        run_unit("A", 0, ["E6"], "abc")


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
    recheck_cache(paths[BENCHMARK_DRAWS])  # draws 0 to 2, as the export runs it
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
                recheck_cache(bad)
        else:
            recheck_cache(bad)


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
    assert out.startswith("loaded 5/200 units generated by this code at commit ")
    assert "runtime" in out and len(table) == 9
    log = json.loads(paths[RUN_LOG].read_text())
    runs = [r for r in log.get("earlier_runs", []) + [log] if r.get("units_computed")]
    assert f"runtime {round(sum(r['runtime_min'] for r in runs), 2)} min" in out  # total over the runs


def test_the_estimator_lists_follow_the_spec():
    assert CPROXY_ESTIMATORS == ("E1", "E8", "E9", "E10") and len(ESTIMATOR_IDS) == 16
