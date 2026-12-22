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

AA, PA, PL = "additive-amplitude", "product-amplitude", "product-lengthscale"
DSP = "dsp_map"
D1 = ["SC", "HP-K", "HP-S", "AQ-flat", "AQ-act", "UD-ell", "UD-prior", "UD-samp",
      "BD-act", "BD-inact", "BD-faces", "EXPL"]
LAST = 199


@pytest.fixture
def tables(tmp_path):
    (tmp_path / "tables").mkdir()
    return tmp_path / "tables"


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def judge(tables, name):
    claim = next(claim for claim in report.CLAIMS if claim.name == name)
    return report.judge(claim, report.reader(tables))[0]


def summary(rows, n_seeds=10):
    """Rows as `summarize` writes them, from (columns, median) pairs."""
    return [{"n_seeds": n_seeds, **where, "median": median, "low": median, "high": median}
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
    """`contraction_by_t`; the within_sd of the inactive group is 0.4 on the first family and 1.2 on the rest,
    and on the model's own inactive set the contraction is 0.07 and the ks 0.08."""
    rows = []
    for family in common.FAMILIES:
        for method in (AA, PA):
            for t in (100, LAST):
                own = method == AA and t == LAST  # the other rows would reverse the verdict
                for group, quantity, value in (("inactive", "contraction", inactive[family]),
                                               ("inactive", "ks", ks[family]),
                                               ("inactive", "within_sd", split(0.4, 1, 1.2)[family]),
                                               ("active", "within_sd", 9.0),
                                               ("model_inactive", "contraction", 0.07),
                                               ("model_inactive", "ks", 0.08),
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


@pytest.mark.parametrize("inactive, verdict", [(0.05, "supported"), (0.4, "contradicted")])
def test_ud_ell_quotes_what_tells_a_stuck_chain_from_a_contracted_one(tables, inactive, verdict):
    write_contraction(tables, split(inactive, 8, 0), split(0.05, 8, 0), split(0.9, 8, 0))
    row = judge(tables, "UD-ell")
    assert row["verdict"] == verdict
    assert ("within_sd of the inactive kernel_ell median 1.200, 0.400 to 1.200 over 8 families, against the "
            "prior's 1.5") in row["readout"]
    assert "uniform on (-2, 2) in the log" in row["readout"] and "about 0.39" in row["readout"]


def test_ud_ell_quotes_the_models_own_inactive_set(tables):
    write_contraction(tables, split(0.05, 8, 0), split(0.04, 8, 0), split(0.9, 8, 0))
    row = judge(tables, "UD-ell")
    assert ("contraction and ks of kernel_ell on model_inactive 0.070 and 0.080, on the objective's inactive "
            "set 0.050 and 0.040") in row["readout"]
    # Neither is a condition: without them the verdict stands, and the readout says so.
    common.write_csv(tables / "contraction_by_t.csv", [
        r for r in read(tables / "contraction_by_t.csv")
        if r["group"] != "model_inactive" and r["quantity"] != "within_sd"])
    less = judge(tables, "UD-ell")
    assert (less["verdict"], less["value"]) == (row["verdict"], row["value"]) == ("supported", row["value"])
    assert "within_sd of the inactive kernel_ell absent" in less["readout"]
    assert "on model_inactive absent and absent" in less["readout"]


def test_a_share_is_weighted_by_iterations_and_taken_over_seeds(tables):
    write_shares(tables, "inactive", split(0.3, 8, 0))
    # The seeds' shares are 0.3, 0.15 and 0.9: their median is 0.3 and their mean 0.45.
    factor = {"0": 1.0, "1": 0.5, "2": 3.0}
    common.write_csv(tables / "boundary_per_run.csv", [
        {**row, "share": float(row["share"]) * factor[row["seed"]]}
        for row in read(tables / "boundary_per_run.csv")])
    row = judge(tables, "BD-inact")
    assert (row["value"], row["interval"]) == ("0.300", "0.300 to 0.300")
    assert "on 8 of 8 families" in row["readout"]


def test_every_readout_states_the_smallest_seed_count(tables):
    write_shares(tables, "inactive", split(0.5, 8, 0))
    assert judge(tables, "BD-inact")["readout"].endswith("smallest n_seeds 3")
    # One family with a single seed is enough to show.
    rows = [row for row in read(tables / "boundary_per_run.csv")
            if row["family"] != "decoupled" or row["seed"] == "0"]
    common.write_csv(tables / "boundary_per_run.csv", rows)
    row = judge(tables, "BD-inact")
    assert row["verdict"] == "contradicted" and row["readout"].endswith("smallest n_seeds 1")


def test_a_derived_number_has_the_seed_count_of_its_smallest_input(tables):
    write_contraction(tables, split(0.05, 8, 0), split(0.05, 8, 0), split(0.5, 8, 0))
    rows = read(tables / "contraction_by_t.csv")
    for row in rows:
        if (row["family"], row["group"], row["quantity"]) == ("decoupled", "active", "contraction"):
            row["n_seeds"] = 4
    common.write_csv(tables / "contraction_by_t.csv", rows)
    assert "smallest n_seeds 4" in judge(tables, "UD-ell")["readout"]


def write_sobol_fits(tables, ns=(100, 200)):
    """`lengthscale_vs_n` and `profile_flatness_summary`: AA's rows at n = 200 hold the numbers below, scaled by
    1.5 on decoupled, and every row that must not be read says 8.888."""
    def rows(names, keys, own):
        return [{"family": family, "cell": cell, "n": n, **dict(zip(names, key)),
                 "median": (own[key] * (1.5 if family == "decoupled" else 1) if key in own
                            and (cell, n) == (AA, 200) else 8.888),
                 "low": 8.888, "high": 8.888, "n_seeds": 9 if family == "decoupled" else 10,
                 "share_fits_ok": 0.2 if family == "decoupled" else 0.1}
                for family in ("aligned3", "decoupled") for cell in (AA, PA) for n in ns for key in keys]
    readouts = {("inactive", "kernel_ell", "within_contraction"): 0.04, ("inactive", "kernel_ell", "ks"): 0.06,
                ("active", "kernel_ell", "within_contraction"): 0.5, ("active", "kernel_ell", "ks"): 0.4}
    others = [("active", "_a_sq", "ks"), ("inactive", "kernel_ell", "contraction")]
    common.write_csv(tables / "lengthscale_vs_n.csv",
                     rows(("group", "site", "quantity"), [*others, *readouts], readouts))
    ranges = {("inactive", "range_likelihood"): 0.002, ("active", "range_likelihood"): 30.0}
    common.write_csv(tables / "profile_flatness_summary.csv",
                     rows(("role", "quantity"), [("active", "range_log_prior"), *ranges], ranges))


def test_ud_ell_quotes_the_sobol_designs_without_resting_on_them(tables):
    write_contraction(tables, split(0.05, 8, 0), split(0.05, 8, 0), split(0.5, 8, 0))
    before = judge(tables, "UD-ell")
    assert before["verdict"] == "supported" and "Sobol" not in before["readout"]
    write_sobol_fits(tables)
    row = judge(tables, "UD-ell")
    text = row["readout"]
    assert "exploratory" in text and "no condition" in text and "8.888" not in text and "posterior" not in text
    assert ("kernel_ell of AA at n = 200, inactive against active: aligned3 within_contraction 0.0400 against "
            "0.500, ks 0.0600 against 0.400") in text
    assert "decoupled within_contraction 0.0600 against 0.750, ks 0.0900 against 0.600" in text
    assert "aligned3 0.00200 against 30.0; decoupled 0.00300 against 45.0" in text
    assert "aligned3 0.10 of 10 fits, decoupled 0.20 of 9 fits" in text
    assert text.startswith(before["readout"].rsplit("; ", 1)[0]) and text.endswith("smallest n_seeds 10")
    assert {k: v for k, v in row.items() if k != "readout"} == {
        k: v for k, v in before.items() if k != "readout"}


def test_ud_ell_names_what_the_sobol_tables_lack(tables):
    write_contraction(tables, split(0.05, 8, 0), split(0.05, 8, 0), split(0.5, 8, 0))
    write_sobol_fits(tables, ns=(30,))  # as in a smoke run
    assert "no fit of AA at n = 200" in judge(tables, "UD-ell")["readout"]
    write_sobol_fits(tables)
    (tables / "profile_flatness_summary.csv").unlink()
    text = judge(tables, "UD-ell")["readout"]
    assert "within_contraction 0.0400 against 0.500" in text and "aligned3 absent against absent" in text


# --- the other rules ---


def test_bd_act(tables):
    for share, verdict in ((0.11, "supported"), (0.05, "not determined"), (0.01, "contradicted")):
        write_shares(tables, "active_opt_interior", split(share, 6, 0.05))
        row = judge(tables, "BD-act")
        assert row["verdict"] == verdict
        assert '"present already in the prior" is not measured' in row["readout"]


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
    row = judge(tables, "BD-faces")
    assert row["verdict"] == verdict
    assert "with |S| = 10 (aligned10) the vertex condition cannot fail" in row["readout"]
    assert ("more than 16 distinct vertices for |S| = 5 (interaction_g*), 32 for |S| = 6 (anti_aligned) and 128 "
            "for |S| = 8 (decoupled)") in row["readout"]


def test_the_families_have_the_sizes_the_remark_on_bd_faces_names():
    from synthobj.families import FAMILIES
    sizes = {family: FAMILIES[family]().n_active for family in common.FAMILIES}
    assert sizes == {"aligned3": 3, "aligned10": 10, "anti_aligned": 6, "decoupled": 8,
                     **{family: 5 for family in common.FAMILIES if family.startswith("interaction")}}


def write_fits(tables, excluded, in_ell):
    """`sampler_per_fit`: two seeds of ten fits, with the given share of them excluded, and by family the
    share in which the lengthscale group has the largest finite R-hat. PA's fits say the opposite."""
    common.write_csv(tables / "sampler_per_fit.csv", [
        {"family": family, "method": method, "seed": seed, "t": t,
         "excluded": float(t < 10 * excluded) if method == AA else 0.5, "r_hat_max_native": 1.3,
         "r_hat_max_ell": 1.4 if (t < round(10 * in_ell[family])) == (method == AA) else 1.1,
         "r_hat_max_global": "nan"}
        for family in common.FAMILIES for method in (AA, PA) for seed in range(2) for t in range(10)])


@pytest.mark.parametrize("excluded, verdict", [
    (1.0, "supported"), (0.2, "not determined"), (0.0, "contradicted")])
def test_hp_s(tables, excluded, verdict):
    write_fits(tables, excluded, split(0.5, 8, 0))
    assert judge(tables, "HP-S")["verdict"] == verdict


@pytest.mark.parametrize("excluded, in_ell, verdict", [
    (1.0, split(0.5, 6, 0.0), "supported"),
    (1.0, split(0.5, 5, 0.3), "not determined"),
    (0.5, split(0.9, 8, 0), "not determined"),  # the group is there, but the fits pass
    (1.0, split(0.2, 6, 0.9), "contradicted"),
    (0.0, split(0.2, 6, 0.9), "contradicted"),
    (1.0, split(0.3, 8, 0), "not determined"),
])
def test_ud_samp_rests_on_where_the_largest_r_hat_sits(tables, excluded, in_ell, verdict):
    write_fits(tables, excluded, in_ell)
    row = judge(tables, "UD-samp")
    assert row["verdict"] == verdict
    assert "does not show that undetermined directions cause the failure" in row["readout"]


def test_ud_samp_states_the_chance_level_and_the_fits_without_a_finite_r_hat(tables):
    write_fits(tables, 1.0, split(0.5, 8, 0))
    rows = read(tables / "sampler_per_fit.csv")
    for row in rows:
        row["r_hat_max_global"] = 1.2
        if row["method"] == PA:
            row.update(r_hat_max_native="nan", r_hat_max_ell="nan", r_hat_max_global="nan")  # not to be counted
        elif (row["seed"], row["t"]) == ("0", "9"):
            row.update(r_hat_max_native="nan", r_hat_max_ell="nan", r_hat_max_global="nan")
        elif (row["seed"], row["t"]) == ("1", "9"):
            row["r_hat_max_native"] = "nan"
    common.write_csv(tables / "sampler_per_fit.csv", rows)
    row = judge(tables, "UD-samp")
    assert row["verdict"] == "supported"
    assert "100 of the 203 monitored statistics are lengthscales" in row["readout"]
    assert "0.49" in row["readout"]
    assert ("of AA's 160 fits a share of 0.050 has no finite R-hat in any group, which lowers the first share, and "
            "0.100 lacks one in some group") in row["readout"]


def test_a_run_without_any_finite_r_hat_does_not_count_for_ud_samp(tables):
    write_fits(tables, 1.0, split(0.5, 8, 0))
    rows = [{**row, "r_hat_max_native": "nan", "r_hat_max_ell": "nan"}
            for row in read(tables / "sampler_per_fit.csv")]
    common.write_csv(tables / "sampler_per_fit.csv", rows)
    assert judge(tables, "UD-samp")["verdict"] == "not determined"


def write_infogain(tables, ratio, short=()):
    """The ratio at t = 20, where the largest counts, and 0.1 later; the families `short` lack t = 100."""
    common.write_csv(tables / "infogain_by_t.csv", summary([
        ({"family": family, "method": method, "t": t, "quantity": quantity},
         0.0 if quantity == "share_fits_ok" else 0.7 if method == PA else ratio if t == 20 else 0.1)
        for family in common.FAMILIES for method in (AA, PA) for t in common.T_GRID
        for quantity in ("ratio", "share_fits_ok") if not (family in short and t == 100)]))


def test_hp_k(tables):
    for ratio, verdict in ((0.45, "supported"), (0.7, "not determined"), (0.95, "contradicted")):
        write_infogain(tables, ratio)
        row = judge(tables, "HP-K")
        assert row["verdict"] == verdict
        assert "share_fits_ok 0.00" in row["readout"] and "partial" in row["readout"]


def write_kernel_dim(tables, value, n=100, Ds=(10, 20, 100, 1000)):
    """`kernel_dim_by_D` with `value(cell, setting, D)` as the off-diagonal ratio at ell0 = 0.5, and rows of
    another n, ell0, quantity and setting that must not be read."""
    rows = [{"cell": cell, "D": D, "n": n, "setting": setting, "ell0": 0.5, "quantity": quantity,
             "median": value(cell, setting, D), "low": 0, "high": 9, "n_reps": 10}
            for cell in common.CELL_DIRS for setting in ("dense", "sparse") for D in Ds
            for quantity in ("offdiag_sd_over_mean_diag",)]
    others = [{**row, **change, "median": 8.888} for row in rows for change in (
        {"n": 20}, {"ell0": 1.0}, {"quantity": "ratio"}, {"setting": "prior", "ell0": ""})]
    common.write_csv(tables / "kernel_dim_by_D.csv", [*others, *rows])


def test_hp_k_quotes_the_kernel_against_the_dimension_without_resting_on_it(tables):
    values = {(AA, "sparse"): 0.34, (AA, "dense"): 0.5, ("product-lengthscale", "sparse"): 0.25,
              ("product-lengthscale", "dense"): 0.07}
    write_infogain(tables, 0.45)
    before = judge(tables, "HP-K")
    write_kernel_dim(tables, lambda cell, setting, D: values.get((cell, setting), 7.0) + D / 1e6)
    row = judge(tables, "HP-K")
    text = row["readout"]
    assert "partial" not in text and "exploratory" in text and "8.888" not in text and "7.0" not in text
    assert "ell0 = 0.5" in text and "n = 100" in text and "D = 10, 100, 1000" in text
    assert "additive-amplitude sparse 0.340, 0.340, 0.341" in text
    assert "additive-amplitude dense 0.500, 0.500, 0.501" in text
    assert "product-lengthscale sparse 0.250, 0.250, 0.251" in text
    assert "product-lengthscale dense 0.0700, 0.0701, 0.0710" in text
    assert "share_fits_ok 0.00" in text and text.endswith("smallest n_seeds 10")
    assert {k: v for k, v in row.items() if k != "readout"} == {
        k: v for k, v in before.items() if k != "readout"}
    write_infogain(tables, 0.95)  # the rule reads the stored runs alone
    assert judge(tables, "HP-K")["verdict"] == "contradicted"


def test_hp_k_names_the_dimensions_that_the_smoke_scope_lacks(tables):
    write_infogain(tables, 0.45)
    write_kernel_dim(tables, lambda cell, setting, D: 0.3, Ds=(10, 100))
    assert "additive-amplitude sparse 0.300, 0.300, absent" in judge(tables, "HP-K")["readout"]


@pytest.mark.parametrize("ratio, verdict", [(0.4, "supported"), (0.95, "contradicted")])
def test_a_family_with_a_missing_iteration_does_not_count(tables, ratio, verdict):
    write_infogain(tables, ratio, short=common.FAMILIES[:2])
    row = judge(tables, "HP-K")
    assert row["verdict"] == verdict and "of 6 families" in row["readout"]
    write_infogain(tables, ratio, short=common.FAMILIES[:3])
    row = judge(tables, "HP-K")
    assert row["verdict"] == "not determined"
    assert "iterations found of the 10 needed: aligned3 9, aligned10 9, anti_aligned 9" in row["readout"]


@pytest.mark.parametrize("name", ["HP-K", "SC"])
def test_the_last_iteration_alone_decides_nothing(tables, name):
    write_size(tables, 0.4)
    write_infogain(tables, 0.4)
    common.write_csv(tables / "infogain_by_t.csv", [
        row for row in read(tables / "infogain_by_t.csv") if row["t"] == str(LAST)])
    row = judge(tables, name)
    assert row["verdict"] == "not determined" and "aligned3 1," in row["readout"]


def write_size(tables, difference):
    common.write_csv(tables / "size_contrast.csv", [
        *({"kind": "size", "method": AA, "t": t, "difference": value, "n_aligned3": 10, "n_aligned10": 9}
          for t, value in ((100, 0.2), (LAST, difference))),
        {"kind": "size", "method": "sobol", "t": LAST, "difference": 0.25, "n_aligned3": 8, "n_aligned10": 7},
        {"kind": "size", "method": "sobol", "t": 100, "difference": 9.0, "n_aligned3": 8, "n_aligned10": 7},
        *({"kind": "oracle_gap", "family": family, "method": method, "t": t,
           "median": median if (method, t) == (AA, LAST) else 9.0, "low": -0.5, "high": 1.5, "n_seeds": 10}
          for family, median in (("aligned3", 0.125), ("aligned10", 0.75)) for method in (AA, "sobol")
          for t in (100, LAST))])


@pytest.mark.parametrize("difference, ratio, verdict", [
    (0.3, 0.4, "supported"), (0.1, 0.6, "contradicted"),
    (0.3, 0.6, "not determined"), (0.1, 0.4, "not determined"),
])
def test_sc_needs_both_parts(tables, difference, ratio, verdict):
    write_infogain(tables, ratio)
    write_size(tables, difference)
    row = judge(tables, "SC")
    assert row["verdict"] == verdict and "smallest n_seeds 9" in row["readout"]
    assert row["interval"].split("; ")[0] == "none"  # one contrast has no range
    assert row["interval"].split("; ")[1] == f"{ratio:.3f} to {ratio:.3f}"


def test_sc_says_that_the_dimension_was_not_varied(tables):
    write_infogain(tables, 0.4)
    write_size(tables, 0.3)
    text = judge(tables, "SC")["readout"]
    assert "every run has D = 100, so the dependence on d was not varied" in text
    assert "would be expected to hold for any method on a harder problem" in text
    assert "the same difference for sobol 0.250 (smallest n_seeds 7)" in text
    assert ("AA's log10 regret minus that of oracle_S, paired over seeds: aligned3 0.125 [-0.500, 1.500] (n_seeds "
            "10), aligned10 0.750 [-0.500, 1.500] (n_seeds 10)") in text
    assert "9.0" not in text


def test_sc_is_judged_without_the_quoted_contrasts(tables):
    write_infogain(tables, 0.4)
    write_size(tables, 0.3)
    # As the table is without sobol and oracle_S runs: it then has no column `family`.
    common.write_csv(tables / "size_contrast.csv", [
        {k: v for k, v in row.items() if k not in ("family", "median", "low", "high", "n_seeds")}
        for row in read(tables / "size_contrast.csv") if (row["kind"], row["method"]) == ("size", AA)])
    row = judge(tables, "SC")
    assert row["verdict"] == "supported"
    assert "for sobol absent" in row["readout"] and "aligned3 absent, aligned10 absent" in row["readout"]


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


def write_acq(tables, moved, gradient, name="acq_by_group", families=common.FAMILIES, n_seeds=10):
    """The replay table: AA moves the share `moved` of the inactive coordinates, and its gradient per active
    coordinate is `gradient` times that of PL, both at t = all. The rows at t = 199 and of the other group
    would reverse a verdict, and so would PA and dsp_map, whose gradients are 2 and 1/2 times that of AA."""
    rows = []
    for family in families:
        for method in (AA, PL, PA, DSP):
            for t in (LAST, "all"):
                own = t == "all"
                own_gradient = {AA: gradient, PL: 1.0, PA: 2 * gradient, DSP: gradient / 2}[method]
                active = 3.0 * own_gradient if own else 3.0 / (gradient or 1.0)
                for group, quantity, value in (
                        ("inactive", "share_moved", moved if method == AA and own else 0.6 - moved),
                        ("inactive", "share_moved_to_bound", 0.04 if method == AA and own else 0.9),
                        ("active", "share_moved", 0.6 - moved), ("active", "grad_start", active),
                        ("inactive", "grad_start", 1.0 / (gradient or 1.0)),
                        ("all", "share_fits_ok", 0.0 if method == AA and own else 0.9)):
                    rows.append(({"family": family, "method": method, "t": t, "group": group,
                                  "quantity": quantity}, value))
    common.write_csv(tables / f"{name}.csv", summary(rows, n_seeds))


def write_replays(tables):
    """`acq_per_replay`: of AA's 48 replays 12 are reproduced, all on seed 0 of three, so that the median over
    seeds of a run's share would be 0, and 24 have a restart at the stored query; all of PA's do both."""
    common.write_csv(tables / "acq_per_replay.csv", [
        {"family": family, "method": method, "seed": seed, "t": t,
         "reproduced": int(method == PA or (seed == 0 and (t == 20 or family in common.FAMILIES[:4]))),
         "reproduced_any": int(method == PA or t == 20)}
        for family in common.FAMILIES for method in (AA, PA) for seed in range(3) for t in (20, LAST)])


@pytest.mark.parametrize("moved, gradient, flat, act", [
    (0.05, 2.0, "supported", "supported"), (0.3, 1.5, "not determined", "not determined"),
    (0.55, 1.0, "contradicted", "contradicted"),
])
def test_the_rules_on_the_replays_read_the_mean_over_t(tables, moved, gradient, flat, act):
    write_acq(tables, moved, gradient)
    row = judge(tables, "AQ-flat")
    assert (row["verdict"], row["value"]) == (flat, f"{moved:.3f}")
    row = judge(tables, "AQ-act")
    assert (row["verdict"], row["value"]) == (act, f"{gradient:.3f}")


def test_aq_act_reads_the_distance_based_kernel_and_quotes_the_others(tables):
    write_acq(tables, 0.05, 2.0)
    rows = [row for row in read(tables / "acq_by_group.csv")
            if (row["method"], row["family"]) != (DSP, "decoupled")]
    for row in rows:
        if row["method"] == PA:
            row["n_seeds"] = 6
    common.write_csv(tables / "acq_by_group.csv", rows)
    row = judge(tables, "AQ-act")
    assert (row["verdict"], row["value"]) == ("supported", "2.000")
    assert "AA over PL" in row["readout"]
    assert ("the same ratio over PA 0.500 (8 families, smallest n_seeds 6), over dsp_map 2.000 (7 families, "
            "smallest n_seeds 10)") in row["readout"]
    assert row["readout"].endswith("smallest n_seeds 10")  # of the numbers the rule reads
    common.write_csv(tables / "acq_by_group.csv", [r for r in rows if r["method"] in (AA, PL)])
    row = judge(tables, "AQ-act")
    assert row["verdict"] == "supported" and "over PA none, over dsp_map none" in row["readout"]


@pytest.mark.parametrize("name, value", [("AQ-flat", "0.080"), ("AQ-act", "1.700")])
def test_a_replay_claim_quotes_the_reproduced_replays_without_resting_on_them(tables, name, value):
    write_acq(tables, 0.05, 2.0)
    write_acq(tables, 0.08, 1.7, "acq_by_group_reproduced", families=common.FAMILIES[:5], n_seeds=4)
    write_replays(tables)
    row = judge(tables, name)
    assert row["verdict"] == "supported" and row["readout"].endswith("smallest n_seeds 10")
    assert f"over the reproduced replays alone {value} (5 families, smallest n_seeds 4)" in row["readout"]
    assert "of AA's 48 replays 0.250 reproduced and 0.500 with some restart at the stored query" in row["readout"]
    assert "share_fits_ok 0.00" in row["readout"]


@pytest.mark.parametrize("name", ["AQ-flat", "AQ-act"])
def test_a_replay_claim_is_judged_without_any_reproduced_replay(tables, name):
    write_acq(tables, 0.05, 2.0)
    row = judge(tables, name)
    assert row["verdict"] == "supported" and "over the reproduced replays alone none" in row["readout"]


def test_aq_flat_remarks_the_share_moved_onto_a_bound(tables):
    write_acq(tables, 0.05, 2.0)
    assert "share of them moved onto a bound 0.040" in judge(tables, "AQ-flat")["readout"]
    assert "onto a bound" not in judge(tables, "AQ-act")["readout"]


@pytest.mark.parametrize("denominator", [0.0, "nan", "", None])
def test_aq_act_without_a_denominator_is_not_determined(tables, denominator):
    common.write_csv(tables / "acq_by_group.csv", summary([
        ({"family": family, "method": method, "group": "active", "t": "all", "quantity": "grad_start"}, value)
        for family in common.FAMILIES for method, value in ((AA, 3.0), (PA, 1.0), (PL, denominator))
        if value is not None]))
    row = judge(tables, "AQ-act")
    assert (row["verdict"], row["value"]) == ("not determined", "none")


def test_ud_prior_points_to_the_existing_analysis_and_is_not_judged(tables):
    (tables / "r2d2_pointer.json").write_text(json.dumps({"snapshot": "sagp_analysis/r2d2/x"}))
    row = judge(tables, "UD-prior")
    assert (row["verdict"], row["value"], row["interval"]) == ("not determined", "sagp_analysis/r2d2/x", "")
    assert row["readout"] == "tested by the existing comparison of the two priors, not judged here"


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
                                 "table", "figure", "note"]
    for row in verdicts:
        assert row["note"].startswith("exploratory;") and "range of the family medians" in row["note"]
    assert [row["claim"] for row in verdicts] == D1

    text = (out / "REPORT.md").read_text()
    first = text.splitlines()[0]
    assert "exploratory" in first and "outside the preregistered questions SQ1 to SQ3" in first
    assert text.index("| bad |") < text.index("| good |") < text.index("| silent |")
    assert r"a\|b" in text and "damaged file" in text
    assert "A note on shares." in text and "A note on something new." in text
    assert "posterior" not in text.replace("not a posterior", "")
    for told in (report.__doc__, text):  # what was changed after the rules were fixed, and what was seen then
        told = " ".join(told.split())
        assert "fixed before" in told and "with one exception" in told and "from PA to PL on 2026-12-22" in told
        assert "one objective and seed only (aligned3, seed 0)" in told
        assert "AA, PL, `dsp_map` and `oracle_S` at two iterations" in told
        assert "AA at one to four iterations and PL at four" in told
        assert "The smoke records had been looked at before the change" in told
        assert "had not been tabulated for more than that one objective" in told
        assert "PA not having been replayed" in told and "No table of the replays over more than one objective" in told
        assert "UD-prior was called supported because" in told and "no threshold" in told
    assert "Where it was found, `tables/r2d2_pointer.json` names its files" in " ".join(text.split())

    found = json.loads((out / "summary.json").read_text())
    assert found["stamp"] == out.name and len(found["report_git_head"]) == 40 and "git_head" not in found
    assert found["crosschecks"] == {"passed": 1, "failed": 1, "not_applicable": 1}
    assert found["inventory"]["synthetic"] == {"expected": 2, "found": 2, "complete": 1}
    assert found["inventory"]["bencher"] == {"expected": 1, "found": 1, "complete": 1}


def test_the_report_holds_the_notes_and_checks_of_the_replay_tables(tables):
    out = tables.parent
    write_acq(tables, 0.05, 2.0)
    write_replays(tables)
    for name, passed in (("crosschecks", 1), ("crosschecks_acq", 0)):
        common.write_csv(tables / f"{name}.csv", [
            {"check": f"of_{name}", "scope": "all", "value": 1, "expected": 1, "tolerance": 0,
             "passed": passed, "note": ""}])
    common.write_csv(tables / "notes_acq.csv", [
        {"table": "acq_by_group", "note": "A note on replays."},
        {"table": "crosschecks_acq", "note": "A note on checks."}])
    assert report.main(["--out", str(out), "--repo", str(REPO)]) == 0
    text = (out / "REPORT.md").read_text()
    assert "- `tables/acq_by_group.csv`: A note on replays." in text and "## Other tables" not in text
    assert text.index("| of_crosschecks_acq |") < text.index("| of_crosschecks |")
    assert f"| {AA} | 48 | 0.250 | 0.500 |" in text and f"| {PA} | 48 | 1.000 | 1.000 |" in text
    assert "one draw of the optimizer's randomness" in text and "`figures/pool_provenance`" in text
    assert json.loads((out / "summary.json").read_text())["crosschecks"] == {
        "passed": 1, "failed": 1, "not_applicable": 0}


def test_the_report_holds_the_notes_and_checks_of_the_kernel_dim_tables(tables):
    out = tables.parent
    write_kernel_dim(tables, lambda cell, setting, D: 0.3)
    common.write_csv(tables / "crosschecks_kernel_dim.csv", [
        {"check": "dense_collapse", "scope": "all", "value": 1, "expected": 1, "tolerance": 0, "passed": 0,
         "note": ""}])
    common.write_csv(tables / "notes_kernel_dim.csv", [
        {"table": "kernel_dim_by_D", "note": "A note on dimensions."},
        {"table": "crosschecks_kernel_dim", "note": "A note on checks."}])
    assert report.main(["--out", str(out), "--repo", str(REPO)]) == 0
    text = (out / "REPORT.md").read_text()
    assert "- `tables/kernel_dim_by_D.csv`: A note on dimensions." in text and "## Other tables" not in text
    assert "| dense_collapse |" in text and "`figures/kernel_dim_heatmap`" in text
    assert "`figures/offdiag_vs_D`" in text and "prior draws" in text
    assert json.loads((out / "summary.json").read_text())["crosschecks"]["failed"] == 1


def test_the_report_holds_the_notes_and_checks_of_the_sobol_fits(tables):
    out = tables.parent
    write_sobol_fits(tables)
    common.write_csv(tables / "crosschecks_sobol_fits.csv", [
        {"check": "fits_found", "scope": "all", "value": 319, "expected": 320, "tolerance": 0, "passed": 0,
         "note": ""}])
    common.write_csv(tables / "notes_sobol_fits.csv", [
        {"table": "lengthscale_vs_n", "note": "A note on designs."},
        {"table": "crosschecks_sobol_fits", "note": "A note on checks."}])
    assert report.main(["--out", str(out), "--repo", str(REPO)]) == 0
    text = (out / "REPORT.md").read_text()
    assert "- `tables/lengthscale_vs_n.csv`: A note on designs." in text and "## Other tables" not in text
    assert "| fits_found |" in text and "`figures/lengthscale_vs_n`" in text
    assert "`figures/profile_active_inactive`" in text and "posterior" not in text.replace("not a posterior", "")
    assert json.loads((out / "summary.json").read_text())["crosschecks"]["failed"] == 1


def test_an_output_without_tables_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="merge"):
        report.main(["--out", str(tmp_path), "--repo", str(REPO)])


def test_report_loads_neither_pandas_nor_matplotlib():
    import subprocess
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import report; "
            "assert not {'pandas', 'matplotlib', 'torch', 'jax'} & set(sys.modules)")
    subprocess.run([sys.executable, "-c", code, str(HERE)], check=True)
