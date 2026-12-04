"""Check results/key_numbers.csv against the docs/spec.md §12.8 results contract (ticket [A6]).

The required keys are read from the "Keys (snake_case)" line of §12.8, with the templates expanded:
- `<scen>`: a, b, c and cproxy (spec §6.4; `Cproxy` in benchmark_draws.csv, lowercased);
- `<id>` in bias_ and rmse_: every estimator in A, B and C, and the four candidates in C-proxy (§6.4);
- `<id>` in cov_ and seratio_: the four candidates only, the methods that report a CI (§6.8, §6.9);
- `<dr|red|random>`: each listed name.

It fails on:
- wrong columns, a missing required key or a duplicated key;
- a unit outside §12.8's list, the `id` unit on any key but goto_ids, or a required key whose unit
  contradicts its name;
- a value that is not a finite number, or an empty source;
- a goto_ids value that is not at most two distinct candidate IDs separated by ';'. It may be empty: when no
  candidate passes the §6.9 rule, the row is there with no value. E1 is never first of two, because §6.9
  makes E1 primary only when no E8, E9 or E10 is in the band, and then there is no co-go-to;
- a benchmark with fewer than 20 completed draws in a scenario (the `n_draws_<scen>_n` keys; §6.12's
  minimum), such as a dev run.
Extra keys are allowed (§12.8: "New keys may be added by PR"). They are counted by source; `--extra` lists
them, so a stale one can be found by name.

At the numbers freeze: delete results/key_numbers.csv (record_key never deletes a row), run 01 to 06 with
RUN_MODE=cache (06 stops if a key it cites is missing), then run this check. Run it from inside the repo.

Usage:
    uv run python scripts/check_keys.py                                  # results/key_numbers.csv
    uv run python scripts/check_keys.py results/dev/key_numbers.csv --extra
"""
import argparse
import itertools
import math
import os
import re
import sys
from pathlib import Path

import pandas as pd

os.environ.setdefault("MPLBACKEND", "Agg")  # spec §13: scripts use Agg; the toolkit imports pyplot
from answerkey.toolkit import CANDIDATES, CPROXY_ESTIMATORS, ESTIMATOR_IDS, KEY_UNITS, N_DRAWS, UNIT_SCENARIOS

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "docs" / "spec.md"
COLUMNS = ["key", "value", "unit", "source"]
KEYS_LINE = "Keys (snake_case):"
# Required keys whose unit is not their last word. The spec names no unit for the rv_ keys.
UNIT_OF = {"holm_p_t_red0": "p", "n_needed_019pp": "n", "goto_ids": "id"}
MIN_DRAWS = 20  # spec §6.12: report the completed draws, minimum 20


def spec_templates(spec_text):
    """The backticked names on the §12.8 "Keys (snake_case)" line, in order."""
    lines = [line for line in spec_text.splitlines() if KEYS_LINE in line]
    if len(lines) != 1:
        raise ValueError(f"expected one {KEYS_LINE!r} line in the spec, found {len(lines)}")
    return re.findall(r"`([^`]+)`", lines[0].split(KEYS_LINE, 1)[1])


def scenario_ids(template):
    """(scenario, estimator) pairs that a template with <scen> and <id> needs."""
    graded = template.startswith(("cov_", "seratio_"))
    for s in UNIT_SCENARIOS:
        ids = CANDIDATES if graded else (CPROXY_ESTIMATORS if s == "Cproxy" else ESTIMATOR_IDS)
        yield from ((s, e) for e in ids)


def expand(template):
    """The key names one template stands for."""
    if "<scen>" in template and "<id>" in template:
        names = [template.replace("<scen>", s.lower()).replace("<id>", e.lower()) for s, e in scenario_ids(template)]
    elif "<scen>" in template:
        names = [template.replace("<scen>", s.lower()) for s in UNIT_SCENARIOS]
    else:
        slots = re.findall(r"<([^<>]+)>", template)
        names = [template]
        for slot in slots:
            if "|" not in slot:
                raise ValueError(f"no rule to expand <{slot}> in {template!r}")
            names = [n.replace(f"<{slot}>", choice, 1) for n in names for choice in slot.split("|")]
    if any(c in name for name in names for c in "<>|"):
        raise ValueError(f"could not fully expand {template!r}")
    return names


def required_keys(spec_text):
    names = list(itertools.chain.from_iterable(expand(t) for t in spec_templates(spec_text)))
    if len(names) != len(set(names)):
        raise ValueError("the spec's key list expands to a duplicated name")
    return names


def expected_unit(key):
    """The unit a required key's name implies, or None when the name implies none."""
    if key in UNIT_OF:
        return UNIT_OF[key]
    if key.startswith("seratio_"):
        return "ratio"
    last = key.rsplit("_", 1)[-1]
    return last if last in KEY_UNITS else None


def read_keys(path):
    """key_numbers.csv with every value as text, so an empty goto_ids stays '' instead of NaN."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def check(table, required):
    """A list of problems; empty when the file meets the contract."""
    if list(table.columns) != COLUMNS:
        return [f"columns are {list(table.columns)}, expected {COLUMNS}"]
    errors = [f"duplicated key: {k}" for k in sorted(set(table.key[table.key.duplicated()]))]
    rows = table.drop_duplicates("key").set_index("key")
    required_set = set(required)
    errors += [f"missing key: {k}" for k in required if k not in rows.index]
    for key, row in rows.iterrows():
        if row["unit"] not in KEY_UNITS:
            errors.append(f"{key}: unit {row['unit']!r} is not one of {KEY_UNITS}")
        elif key == "goto_ids" and row["unit"] != "id":
            errors.append(f"goto_ids: unit must be 'id' (§12.8), not {row['unit']!r}")
        elif key != "goto_ids" and row["unit"] == "id":
            errors.append(f"{key}: the unit 'id' is reserved for goto_ids (§12.8)")
        elif key in required_set and expected_unit(key) not in (None, row["unit"]):
            errors.append(f"{key}: unit {row['unit']!r}, but the name implies {expected_unit(key)!r}")
        if not row["source"].strip():
            errors.append(f"{key}: no source")
        if key == "goto_ids":
            ids = row["value"].split(";") if row["value"] else []
            if (len(ids) > 2 or len(set(ids)) != len(ids) or not set(ids) <= set(CANDIDATES)
                    or (len(ids) == 2 and ids[0] == "E1")):
                errors.append(f"goto_ids: {row['value']!r} is not at most two distinct IDs from {CANDIDATES} "
                              "separated by ';', with E1 never first of two (§6.9)")
        else:
            try:
                finite = math.isfinite(float(row["value"]))
            except ValueError:
                finite = False
            if not finite:
                errors.append(f"{key}: value {row['value']!r} is not a finite number")
            elif re.fullmatch(r"n_draws_[a-z]+_n", key) and float(row["value"]) < MIN_DRAWS:
                errors.append(f"{key}: {row['value']} completed draws, below the §6.12 minimum of {MIN_DRAWS} "
                              "(a dev or partial run?)")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", nargs="?", type=Path, default=ROOT / "results" / "key_numbers.csv")
    parser.add_argument("--extra", action="store_true", help="also list every key the spec does not name")
    args = parser.parse_args()

    required = required_keys(SPEC.read_text(encoding="utf-8"))
    if not args.path.exists():
        sys.exit(f"error: {args.path} not found (run 01 to 06 with RUN_MODE=cache first)\nkey checks failed")
    table = read_keys(args.path)
    errors = check(table, required)
    if list(table.columns) != COLUMNS:
        sys.exit(f"error: {errors[0]}\nkey checks failed")
    extra = table[~table.key.isin(required)]
    print(f"{args.path}: {len(table)} rows; {len(required)} §12.8 keys required, "
          f"{len(set(required) & set(table.key))} present; {len(extra)} extra keys")
    for source, keys in extra.groupby("source").key:
        print(f"  extra from {source}: {len(keys)}" + (f": {', '.join(keys)}" if args.extra else ""))
    draws = pd.to_numeric(table.set_index("key").value.filter(regex=r"^n_draws_[a-z]+_n$"), errors="coerce")
    if (draws != N_DRAWS).any():
        print(f"  note: completed draws {draws.to_dict()}, not {N_DRAWS} everywhere; report them as §6.12 says")
    for err in errors:
        print(f"error: {err}")
    print("key checks failed" if errors else "key checks passed")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
