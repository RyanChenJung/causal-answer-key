"""scripts/check_keys.py checks key_numbers.csv against the spec §12.8 key list (ticket [A6])."""
import importlib.util
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from answerkey import toolkit

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_keys", ROOT / "scripts" / "check_keys.py")
check_keys = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_keys)

REQUIRED = check_keys.required_keys(check_keys.SPEC.read_text(encoding="utf-8"))


def complete_table(goto="E9;E8"):
    """Every required key with the unit its name implies (ratio for the rv_ keys) and a valid value."""
    rows = [{"key": k, "value": "0.5", "unit": check_keys.expected_unit(k) or "ratio", "source": "test"}
            for k in REQUIRED]
    table = pd.DataFrame(rows, dtype=str)
    table.loc[table.key == "goto_ids", "value"] = goto
    return table


def edited(key, **changes):
    table = complete_table()
    for column, value in changes.items():
        table.loc[table.key == key, column] = value
    return table


def test_spec_key_list_expands_to_169_keys():
    assert len(REQUIRED) == 169 == len(set(REQUIRED))
    families = pd.Series(REQUIRED).str.extract(r"^(naive|bias|rmse|cov|seratio|list_value)_")[0].value_counts()
    assert families.to_dict() == {"bias": 52, "rmse": 52, "cov": 16, "seratio": 16, "naive": 5, "list_value": 3}
    # naive_a0_pp is a fixed name; the template gives naive_a/b/c/cproxy_pp.
    assert {"naive_a0_pp", "naive_cproxy_pp", "e8_a0_pp", "goto_ids", "rv_e9_c0"} <= set(REQUIRED)


def test_template_ids_follow_the_scenario():
    assert {"bias_a_r0_pp", "rmse_c_e5d_pp", "bias_cproxy_e8_pp", "cov_cproxy_e10_pct", "seratio_b_e1"} <= set(REQUIRED)
    # C-proxy runs only the candidates (§6.4); coverage and SE ratio exist only for them (§6.8).
    assert not {"bias_cproxy_r0_pp", "cov_a_r0_pct", "seratio_a_e11", "bias_rct_e1_pp"} & set(REQUIRED)
    assert [k for k in REQUIRED if k.startswith("list_value_")] == [
        "list_value_dr_per1000", "list_value_red_per1000", "list_value_random_per1000"]


@pytest.mark.parametrize("key, unit", [
    ("bias_a_e1_pp", "pp"), ("cov_a_e1_pct", "pct"), ("seratio_a_e1", "ratio"), ("list_value_dr_per1000", "per1000"),
    ("ate_dollars_usd", "usd"), ("joint_f_p", "p"), ("holm_p_t_red0", "p"), ("n_needed_019pp", "n"),
    ("goto_ids", "id"), ("rv_e1_c0", None),
])
def test_expected_units_are_the_writers_units(key, unit):
    # The units 01, 03 (metrics_keys) and 05 write; pinned here because complete_table() is built from them.
    assert check_keys.expected_unit(key) == unit


def test_a_complete_file_passes():
    assert check_keys.check(complete_table(), REQUIRED) == []
    assert check_keys.check(complete_table(goto="E10"), REQUIRED) == []


def test_empty_goto_ids_from_record_key_passes(monkeypatch, tmp_path):
    # With no passer, 03 records goto_ids as ''. Read back with pandas defaults it would be NaN.
    monkeypatch.setattr(toolkit, "results_path", lambda name, dev=None: tmp_path / name)
    for _, row in complete_table().iterrows():
        value = "" if row.key == "goto_ids" else float(row.value)
        toolkit.record_key(row.key, value, row.unit, row.source)
    table = check_keys.read_keys(tmp_path / "key_numbers.csv")
    assert table.set_index("key").loc["goto_ids", "value"] == ""
    assert check_keys.check(table, REQUIRED) == []


def test_missing_and_duplicated_keys_fail():
    table = complete_table()
    table = table[table.key != "rv_e1_c0"]
    assert check_keys.check(table, REQUIRED) == ["missing key: rv_e1_c0"]
    table = complete_table()
    again = table[table.key == "truth_ate_pp"].assign(value="0.7", source="other")
    table = pd.concat([table, again], ignore_index=True)
    assert check_keys.check(table, REQUIRED) == ["duplicated key: truth_ate_pp"]


@pytest.mark.parametrize("key, unit", [
    ("bias_a_e1_pp", "pct"),          # contradicts its name
    ("seratio_a_e1", "pp"),           # SE ratios are ratios
    ("n_needed_019pp", "pp"),         # a count, despite the 019pp in its name
    ("holm_p_t_red0", "ratio"),
    ("truth_ate_pp", "percent"),      # not a §12.8 unit
    ("rv_e1_c0", "RATIO"),            # units are lower case; the rv_ names imply no unit
    ("truth_ate_pp", "id"),           # id is reserved for goto_ids
    ("goto_ids", "n"),
])
def test_wrong_units_fail(key, unit):
    errors = check_keys.check(edited(key, unit=unit), REQUIRED)
    assert len(errors) == 1 and errors[0].startswith(f"{key}: ")


def test_extra_keys_may_use_any_listed_unit_but_not_id():
    extra = pd.DataFrame([{"key": "factorial_p_ratio", "value": "0.3", "unit": "p", "source": "test"}])
    assert check_keys.check(pd.concat([complete_table(), extra], ignore_index=True), REQUIRED) == []
    extra["unit"] = "id"
    assert len(check_keys.check(pd.concat([complete_table(), extra], ignore_index=True), REQUIRED)) == 1


@pytest.mark.parametrize("value", ["", "nan", "inf", "-inf", "abc", "0.4,0.5"])
def test_non_finite_values_fail(value):
    assert check_keys.check(edited("bias_a_e8_pp", value=value), REQUIRED) == [
        f"bias_a_e8_pp: value {value!r} is not a finite number"]


@pytest.mark.parametrize("value", ["E9;E8;E1", "E9;E9", "E2", "e9", "E9,E8", "E9;", "E1;E9"])
def test_bad_goto_ids_fail(value):
    errors = check_keys.check(edited("goto_ids", value=value), REQUIRED)
    assert len(errors) == 1 and errors[0].startswith("goto_ids: ")


@pytest.mark.parametrize("value", ["E1", "E10;E1", ""])
def test_goto_ids_orders_the_rule_can_produce_pass(value):
    assert check_keys.check(edited("goto_ids", value=value), REQUIRED) == []


def test_too_few_completed_draws_fail():
    draws = pd.DataFrame([{"key": f"n_draws_{s}_n", "value": n, "unit": "n", "source": "test"}
                          for s, n in [("a", "50"), ("b", "20"), ("c", "3")]])
    assert check_keys.check(pd.concat([complete_table(), draws], ignore_index=True), REQUIRED) == [
        "n_draws_c_n: 3 completed draws, below the §6.12 minimum of 20 (a dev or partial run?)"]


def test_a_missing_source_and_wrong_columns_fail():
    assert check_keys.check(edited("truth_ate_pp", source=" "), REQUIRED) == ["truth_ate_pp: no source"]
    for table in (complete_table().drop(columns="source"), complete_table().assign(note="x"),
                  complete_table()[["value", "key", "unit", "source"]]):
        errors = check_keys.check(table, REQUIRED)
        assert len(errors) == 1 and errors[0].startswith("columns are")


def test_the_spec_line_must_be_there_and_expandable():
    with pytest.raises(ValueError, match="expected one"):
        check_keys.spec_templates("no key list here")
    with pytest.raises(ValueError, match="expected one"):
        check_keys.spec_templates("- Keys (snake_case): `a_pp`.\n| 2 | Keys (snake_case): `b_pp` |")
    with pytest.raises(ValueError, match="duplicated name"):
        check_keys.required_keys("- Keys (snake_case): `truth_ate_pp`, `truth_ate_pp`.")
    with pytest.raises(ValueError, match="could not fully expand"):
        check_keys.required_keys("- Keys (snake_case): `bias_<scen>_<model>_pp`.")
    with pytest.raises(ValueError, match="no rule to expand"):
        check_keys.required_keys("- Keys (snake_case): `truth_ate_pp`, `rv_<model>_c0`.")


def run_script(*args):
    return subprocess.run([sys.executable, "scripts/check_keys.py", *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True)


def test_command_line_exit_codes(tmp_path):
    good, empty_goto, bad, columns = (tmp_path / f"{n}.csv" for n in ("good", "empty_goto", "bad", "columns"))
    complete_table().to_csv(good, index=False)
    complete_table(goto="").to_csv(empty_goto, index=False)
    complete_table().iloc[1:].to_csv(bad, index=False)
    complete_table().drop(columns="source").to_csv(columns, index=False)
    for path in (good, empty_goto):
        ok = run_script(path)
        assert ok.returncode == 0 and "key checks passed" in ok.stdout
    failed = run_script(bad)
    assert failed.returncode == 1 and f"missing key: {REQUIRED[0]}" in failed.stdout
    for path in (columns, tmp_path / "absent.csv"):
        failed = run_script(path)
        assert failed.returncode == 1 and "key checks failed" in failed.stderr and "Traceback" not in failed.stderr


def test_extra_keys_are_counted_by_source_and_listed(tmp_path):
    path = tmp_path / "extra.csv"
    extra = pd.DataFrame([{"key": k, "value": "0.1", "unit": "pp", "source": "03_benchmark 5.5"}
                          for k in ("score_e9_pp", "score_e8_pp")])
    pd.concat([complete_table(), extra], ignore_index=True).to_csv(path, index=False)
    assert "2 extra keys\n  extra from 03_benchmark 5.5: 2\n" in run_script(path).stdout
    assert "extra from 03_benchmark 5.5: 2: score_e9_pp, score_e8_pp" in run_script(path, "--extra").stdout
