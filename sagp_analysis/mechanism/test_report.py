"""Tests of the verdict rules and the report, on hand-made tables with the columns `tier_a.py` writes."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(HERE)]

import common  # noqa: E402
import report  # noqa: E402

AA, PA = "additive-amplitude", "product-amplitude"
D1 = ["SC", "HP-K", "HP-S", "AQ-flat", "AQ-act", "UD-ell", "UD-prior", "UD-samp",
      "BD-act", "BD-inact", "BD-faces", "EXPL"]
LAST = 199


@pytest.fixture
def tables(tmp_path):
    (tmp_path / "tables").mkdir()
    return tmp_path / "tables"


def judge(tables, name):
    claim = next(claim for claim in report.CLAIMS if claim.name == name)
    return report.judge(claim, report.reader(tables))[0]


def summary(rows):
    """Rows as `summarize` writes them, from (columns, median) pairs."""
    return [{**where, "median": median, "low": median, "high": median, "n_seeds": 10}
            for where, median in rows]


def split(first, n, second):
    """The first `n` families with one value, the rest with another."""
    return {family: first if i < n else second for i, family in enumerate(common.FAMILIES)}


def write_shares(tables, group, by_family):
    """`boundary_per_run`: three seeds, whose bins of 20, 60 and 100 iterations average to the value."""
    common.write_csv(tables / "boundary_per_run.csv", [
        {"family": family, "method": method, "seed": seed, "group": g, "band": band, "t_bin": t_bin,
         "n_iterations": n, "share": value if (method, g, band) == (AA, group, 0.0) else 0.5}
        for family, share in by_family.items() for method in (AA, "sobol")
        for g in (group, "active") for band in (0.0, 0.05) for seed in range(3)
        # 20 * 0 + 60 * 0 + 100 * 1.8 share = 180 share
        for t_bin, n, value in (("20-39", 20, 0.0), ("40-99", 60, 0.0), ("100-199", 100, 1.8 * share))])


def write_contraction(tables, inactive, ks, active):
    rows = []
    for family in common.FAMILIES:
        for method in (AA, PA):
            for t in (100, LAST):
                own = method == AA and t == LAST  # the other rows would reverse the verdict
                for group, quantity, value in (("inactive", "contraction", inactive[family]),
                                               ("inactive", "ks", ks[family]),
                                               ("active", "contraction", active[family])):
                    rows.append(({"family": family, "method": method, "group": group,
                                  "site": "kernel_ell", "t": t, "quantity": quantity},
                                 value if own else 0.25))
    common.write_csv(tables / "contraction_by_t.csv", summary(rows))


# --- the two rules the plan gives ---


@pytest.mark.parametrize("name, by_family, verdict", [
    ("BD-inact", split(0.11, 6, 0.0), "contradicted"),
    ("BD-inact", split(0.01, 6, 0.9), "supported"),
    ("BD-inact", split(0.11, 5, 0.0), "not determined"),
    ("BD-inact", split(0.05, 8, 0.0), "not determined"),
])
def test_verdict_rules_on_synthetic_tables(tables, name, by_family, verdict):
    write_shares(tables, "inactive", by_family)
    assert judge(tables, name)["verdict"] == verdict


@pytest.mark.parametrize("inactive, ks, active, verdict", [
    (split(0.05, 6, 0.5), split(0.05, 6, 0.5), split(0.5, 8, 0), "supported"),
    (split(0.35, 6, 0.0), split(0.05, 8, 0), split(0.9, 8, 0), "contradicted"),
    (split(0.05, 8, 0), split(0.2, 3, 0.05), split(0.5, 8, 0), "not determined"),  # KS on 5
    (split(0.05, 8, 0), split(0.05, 8, 0), split(0.2, 8, 0), "not determined"),  # gap 0.15
    (split(0.2, 8, 0), split(0.05, 8, 0), split(0.9, 8, 0), "not determined"),
])
def test_verdict_rule_of_ud_ell(tables, inactive, ks, active, verdict):
    write_contraction(tables, inactive, ks, active)
    assert judge(tables, "UD-ell")["verdict"] == verdict


def test_ud_ell_needs_contraction_and_ks_on_the_same_families(tables):
    # Each is below 0.10 on 6 families, but both only on 4.
    ks = dict(zip(common.FAMILIES, (0.5, 0.5, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05)))
    write_contraction(tables, split(0.05, 6, 0.2), ks, split(0.9, 8, 0))
    assert judge(tables, "UD-ell")["verdict"] == "not determined"


def test_a_share_is_weighted_by_iterations_and_taken_over_seeds(tables):
    write_shares(tables, "inactive", split(0.3, 8, 0))
    row = judge(tables, "BD-inact")
    assert (row["value"], row["interval"]) == ("0.300", "0.300 to 0.300")
    assert "on 8 of 8 families" in row["readout"]


# --- the other rules ---


def test_bd_act(tables):
    for share, verdict in ((0.11, "supported"), (0.05, "not determined"), (0.01, "contradicted")):
        write_shares(tables, "active_opt_interior", split(share, 6, 0.05))
        assert judge(tables, "BD-act")["verdict"] == verdict


@pytest.mark.parametrize("faces, vertices, verdict", [
    (5.4, 4, "supported"), (5, 4, "not determined"), (2.9, 1, "contradicted"), (6, 5, "contradicted"),
])
def test_bd_faces(tables, faces, vertices, verdict):
    # |S| = 3: 6 faces and 8 vertices.
    common.write_csv(tables / "faces_by_t.csv", [
        {**row, "n_faces": 6} for row in summary([
            ({"family": family, "method": AA, "t": t, "quantity": quantity}, value if t == LAST else 0)
            for family in common.FAMILIES for t in (100, LAST)
            for quantity, value in (("faces_visited", faces), ("vertices_visited", vertices))])])
    assert judge(tables, "BD-faces")["verdict"] == verdict


@pytest.mark.parametrize("excluded, verdict", [
    (1.0, "supported"), (0.25, "not determined"), (0.0, "contradicted")])
def test_sampler_rules(tables, excluded, verdict):
    common.write_csv(tables / "sampler_per_fit.csv", [
        {"family": family, "method": method, "seed": seed, "t": t,
         "excluded": float(t < 4 * excluded) if method == AA else 0.5,
         "r_hat_max_native": "nan", "r_hat_max_ell": 1.4 if t else 1.1, "r_hat_max_global": 1.2}
        for family in common.FAMILIES for method in (AA, PA) for seed in range(2) for t in range(4)])
    assert judge(tables, "HP-S")["verdict"] == verdict
    row = judge(tables, "UD-samp")
    assert row["verdict"] == verdict
    assert "in the group ell (75 % of 64 fits)" in row["readout"]


def write_infogain(tables, ratio):
    # The largest over the iterations counts, wherever it is.
    common.write_csv(tables / "infogain_by_t.csv", summary([
        ({"family": family, "method": method, "t": t, "quantity": "ratio"},
         (ratio if t == 20 else 0.1) if method == AA else 0.7)
        for family in common.FAMILIES for method in (AA, PA) for t in (20, LAST)] + [
        ({"family": "aligned3", "method": method, "t": LAST, "quantity": "share_fits_ok"}, share)
        for method, share in ((AA, 0.0), (PA, 0.5))]))


def test_hp_k(tables):
    for ratio, verdict in ((0.45, "supported"), (0.7, "not determined"), (0.95, "contradicted")):
        write_infogain(tables, ratio)
        row = judge(tables, "HP-K")
        assert row["verdict"] == verdict and "share_fits_ok 0.00; partial" in row["readout"]


@pytest.mark.parametrize("difference, ratio, verdict", [
    (0.3, 0.4, "supported"), (0.1, 0.6, "contradicted"),
    (0.3, 0.6, "not determined"), (0.1, 0.4, "not determined"),
])
def test_sc_needs_both_parts(tables, difference, ratio, verdict):
    write_infogain(tables, ratio)
    common.write_csv(tables / "size_contrast.csv", [
        {"kind": "size", "method": AA, "t": 100, "difference": 0.2, "n_aligned3": 10},
        {"kind": "size", "method": AA, "t": LAST, "difference": difference, "n_aligned3": 10},
        {"kind": "oracle_gap", "family": "aligned3", "method": AA, "t": LAST, "median": 9.0}])
    assert judge(tables, "SC")["verdict"] == verdict


@pytest.mark.parametrize("active, inactive, verdict", [
    (0.7, 1.0, "supported"), (0.9, 1.0, "not determined"), (1.0, 1.0, "contradicted"),
    (0.7, 1.3, "contradicted"), (0.7, 0.7, "contradicted"),
])
def test_expl(tables, active, inactive, verdict):
    common.write_csv(tables / "otsd_by_t.csv", summary([
        ({"family": family, "method": AA, "space": space, "t": LAST, "quantity": quantity},
         value if quantity == "ratio_to_sobol" else 50.0)
        for family in common.FAMILIES for space, value in (("active", active), ("inactive", inactive))
        for quantity in ("otsd", "ratio_to_sobol")]))
    assert judge(tables, "EXPL")["verdict"] == verdict


@pytest.mark.parametrize("moved, gradient, flat, act", [
    (0.05, 2.0, "supported", "supported"), (0.3, 1.5, "not determined", "not determined"),
    (0.6, 1.0, "contradicted", "contradicted"),
])
def test_the_rules_that_wait_for_the_replays(tables, moved, gradient, flat, act):
    common.write_csv(tables / "acq_by_group.csv", summary([
        ({"family": family, "method": method, "group": group, "t": LAST, "quantity": quantity}, value)
        for family in common.FAMILIES for method, group, quantity, value in (
            (AA, "inactive", "share_moved", moved), (AA, "active", "grad_start", 3 * gradient),
            (PA, "active", "grad_start", 3.0))]))
    assert judge(tables, "AQ-flat")["verdict"] == flat
    assert judge(tables, "AQ-act")["verdict"] == act


def test_ud_prior_points_to_the_existing_analysis(tables):
    (tables / "r2d2_pointer.json").write_text(json.dumps({"snapshot": "sagp_analysis/r2d2/x"}))
    row = judge(tables, "UD-prior")
    assert (row["verdict"], row["value"]) == ("supported", "sagp_analysis/r2d2/x")


# --- all claims ---


def test_every_claim_of_D1_has_a_rule():
    assert [claim.name for claim in report.CLAIMS] == D1
    for claim in report.CLAIMS:
        assert claim.expectation and claim.table and claim.figure
        assert claim.readouts or claim.name == "UD-prior"
        assert f"\n{claim.name}:" in report.__doc__


def test_a_readout_cannot_both_hold_and_fail():
    values = [x / 100 for x in range(-100, 301)]
    for claim in report.CLAIMS:
        for readout in claim.readouts:
            assert not any(readout.fails and readout.holds(v) and readout.fails(v) for v in values)


@pytest.mark.parametrize("name", D1)
def test_missing_table_is_not_determined(tables, name):
    row = judge(tables, name)
    assert (row["verdict"], row["readout"], row["value"]) == ("not determined", "table missing", "")


def test_bencher_rows_are_no_families(tables):
    write_shares(tables, "inactive", {**split(0.5, 5, 0.0), **dict.fromkeys(common.BENCH_TASKS, 0.5)})
    row = judge(tables, "BD-inact")
    assert row["verdict"] == "not determined" and "of 8 families" in row["readout"]


# --- the files ---


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_the_three_files(tables):
    out = tables.parent
    write_shares(tables, "inactive", split(0.5, 8, 0))
    common.write_csv(tables / "crosschecks.csv", [
        {"check": check, "scope": "a|b", "value": 1, "expected": 1, "tolerance": 0, "passed": passed,
         "note": ""} for check, passed in (("good", 1), ("silent", ""), ("bad", 0))])
    common.write_csv(tables / "inventory.csv", [
        {"family": family, "method": AA, "seed": 0, "expected": 1, "found": 1, "complete": complete,
         "reason": reason}
        for family, complete, reason in (("aligned3", 1, ""), ("decoupled", 0, "damaged file"),
                                         ("rover", 1, ""))])
    common.write_csv(tables / "notes.csv", [
        {"table": "boundary_per_run", "note": "A note on shares."},
        {"table": "a_later_table", "note": "A note on something new."}])
    assert report.main(["--out", str(out), "--repo", str(REPO)]) == 0

    verdicts = read(out / "verdicts.csv")
    assert list(verdicts[0]) == ["claim", "expectation", "readout", "value", "interval", "verdict",
                                 "table", "figure"]
    assert [row["claim"] for row in verdicts] == D1

    text = (out / "REPORT.md").read_text()
    first = text.splitlines()[0]
    assert "exploratory" in first and "outside the preregistered questions SQ1 to SQ3" in first
    assert text.index("| bad |") < text.index("| good |") < text.index("| silent |")
    assert r"a\|b" in text and "damaged file" in text
    assert "A note on shares." in text and "A note on something new." in text
    assert "posterior" not in text.replace("not a posterior", "")

    found = json.loads((out / "summary.json").read_text())
    assert found["stamp"] == out.name and len(found["git_head"]) == 40
    assert found["crosschecks"] == {"passed": 1, "failed": 1, "not_applicable": 1}
    assert found["inventory"]["synthetic"] == {"expected": 2, "found": 2, "complete": 1}
    assert found["inventory"]["bencher"] == {"expected": 1, "found": 1, "complete": 1}


def test_an_output_without_tables_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="merge"):
        report.main(["--out", str(tmp_path), "--repo", str(REPO)])


def test_report_loads_neither_pandas_nor_matplotlib():
    import subprocess
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import report; "
            "assert not {'pandas', 'matplotlib', 'torch', 'jax'} & set(sys.modules)")
    subprocess.run([sys.executable, "-c", code, str(HERE)], check=True)
