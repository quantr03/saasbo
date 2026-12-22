"""Tests of the driver `tier_a.py` on the runs tree of `fixture.py`, whose docstring states its facts.

The fixture's runs have T = 8, so the driver's iteration grids are replaced by `GRID`, and its
objectives are set by hand, so the label lookup is replaced by `labels`. The command line exposes
neither; `main` takes them as arguments. The parts of one `tables` call per family are shared.
"""
from __future__ import annotations

import csv
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(HERE)]

import common  # noqa: E402
import fixture  # noqa: E402
import tier_a  # noqa: E402
from otsd import otsd_path  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:`torch.jit.script` is deprecated:FutureWarning")

AA, DSP, SOBOL = fixture.METHODS
GRID = tier_a.Grid(ts=(3, 5, 7), bins=((3, 7),), design_t=2, check_t=5, smoke_ts=(3, 7),
                   sampler_bins=(5, 3))
SUMMARY = {"quantity", "median", "low", "high", "n_seeds"}


def labels(run, repo):
    return fixture.x_star(run.seed), ()


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def pick(rows, column, **where):
    """The values of `column`, in order, among the rows that match `where` (compared as text)."""
    return [r[column] for r in rows if all(r[k] == str(v) for k, v in where.items())]


def tables(root, out, scope, **options):
    tier_a.run_tables(root, out, REPO, scope, labels=labels, grid=GRID, **options)
    return out / "parts"


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return fixture.build(tmp_path_factory.mktemp("shared") / "runs")


@pytest.fixture(scope="module")
def out(root, tmp_path_factory):
    """The output directory after `tables` on both families and `infogain` on `aligned3`."""
    out = tmp_path_factory.mktemp("out")
    for family in fixture.FAMILIES:
        tables(root, out, family)
    tier_a.run_infogain(root, out, "aligned3", grid=GRID)
    return out


@pytest.fixture(scope="module")
def parts(out):
    return out / "parts"


@pytest.fixture(scope="module")
def bench(root, tmp_path_factory):
    """A Bencher-like tree: `rover` with five seeds, no active set and no known optimum."""
    bench = tmp_path_factory.mktemp("bench") / "runs"
    for method in fixture.METHODS:
        for seed in range(5):
            run_dir = bench / "rover" / method / f"seed{seed:02d}"
            shutil.copytree(root / "aligned3" / method / f"seed{seed % 2:02d}", run_dir)
            edit_manifest(run_dir, family="rover", seed=seed, objective={
                "D": 6, "S": [], "f_star": math.nan, "gamma": math.nan})
            edit_rows(run_dir, lambda rows: [r.update(regret="nan") for r in rows])
    return bench


def edit_manifest(run_dir, **fields):
    path = run_dir / "manifest.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **fields}))


def edit_rows(run_dir, change):
    path = run_dir / "iterations.csv"
    rows = read(path)
    change(rows)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def set_statuses(run_dir, statuses):
    """Set the status of every BO iteration, in `iterations.csv` and in the checkpoint."""
    edit_rows(run_dir, lambda rows: [r.update(status=s) for r, s in zip(rows, statuses, strict=True)])
    with np.load(run_dir / "checkpoint.npz") as data:
        arrays = {k: data[k] for k in data.files}
    np.savez(run_dir / "checkpoint.npz", **{**arrays, "statuses": np.array(statuses)})


# --- the command line ---


@pytest.mark.parametrize("command", [
    ["tables", "--family", "aligned3"], ["tables", "--bench-task", "rover"],
    ["infogain", "--family", "aligned3"], ["merge"],
])
def test_every_subcommand_refuses_an_out_inside_runs(tmp_path, command):
    # The root is empty, so nothing but the guard can raise this.
    runs = tmp_path / "runs"
    runs.mkdir()
    with pytest.raises(ValueError, match="only read"):
        tier_a.main([*command, "--runs", str(runs), "--out", str(runs / "out"), "--repo", str(REPO)])
    assert list(runs.iterdir()) == []


def test_the_grids_default_to_the_shared_constants():
    grid = tier_a.Grid()
    assert (grid.ts, grid.bins, grid.design_t, grid.check_t) == (common.T_GRID, common.T_BINS, 19, 100)
    assert (grid.smoke_ts, grid.sampler_bins) == ((20, 100, 199), (20, 20))


def test_merge_needs_a_root_of_runs(root, out, tmp_path):
    with pytest.raises(SystemExit):
        tier_a.main(["merge", "--out", str(out), "--repo", str(REPO)])
    with pytest.raises(ValueError, match="--runs"):
        tier_a.run_merge(out, REPO, runs=[])
    # Both spellings guard against every root, not the last one alone.
    for roots in (["--runs", str(root), str(tmp_path)], ["--runs", str(root), "--runs", str(tmp_path)]):
        with pytest.raises(ValueError, match="only read"):
            tier_a.main(["merge", "--out", str(root / "out"), "--repo", str(REPO), *roots])


def test_tables_needs_one_scope(tmp_path):
    for scope in ([], ["--family", "aligned3", "--bench-task", "rover"], ["--family", "rover"]):
        with pytest.raises(SystemExit):
            tier_a.main(["tables", "--runs", "r", "--out", str(tmp_path), "--repo", "x", *scope])


# --- tables on a synthetic family ---


@pytest.mark.parametrize("name, columns", {
    "inventory": {"family", "method", "seed", "expected", "found", "complete", "n_samples",
                  "n_coords_rows", "reason"},
    "boundary_by_t": {"family", "method", "group", "band", "t"} | SUMMARY,
    "boundary_per_run": {"family", "method", "seed", "group", "band", "t_bin", "n_iterations", "share",
                         "share_correct_end"},
    "inheritance_by_bin": {"family", "method", "group", "t_bin"} | SUMMARY,
    "faces_by_t": {"family", "method", "n_faces", "t"} | SUMMARY,
    "otsd_by_t": {"family", "method", "space", "t"} | SUMMARY,
    "sampler_by_bin": {"family", "method", "t_bin"} | SUMMARY,
    "regret": {"family", "method", "seed", "t", "z", "median_regret"},
    "trajectory_by_t": {"family", "method", "group", "site", "t"} | SUMMARY,
    "contraction_by_t": {"family", "method", "group", "site", "t"} | SUMMARY,
    "crosschecks": {"check", "scope", "value", "expected", "tolerance", "passed", "note"},
}.items())
def test_tables_writes_every_part(parts, name, columns):
    rows = read(parts / f"{name}__aligned3.csv")
    assert rows and set(rows[0]) == columns


def test_sampler_per_fit_holds_the_cells_only(parts):
    rows = read(parts / "sampler_per_fit__aligned3.csv")
    assert {r["method"] for r in rows} == {AA} and len(rows) == 2 * 5
    assert {"at_cap", "sat_lo", "sat_hi", "excluded", "status"} <= set(rows[0])


def test_inventory_covers_the_whole_grid(parts):
    rows = read(parts / "inventory__aligned3.csv")
    assert len(rows) == 7 * 10 and sum(int(r["complete"]) for r in rows) == 6
    assert set(pick(rows, "reason", complete=1)) == {""}
    assert set(pick(rows, "reason", complete=0)) == {"no run directory"}


def test_boundary_per_run_has_the_known_shares(parts):
    rows = read(parts / "boundary_per_run__aligned3.csv")
    cell = {"method": AA, "band": 0.0, "t_bin": "3-7"}
    assert [float(v) for v in pick(rows, "share", group="inactive", **cell)] == [13 / 20] * 2
    assert pick(rows, "n_iterations", group="inactive", **cell) == ["5", "5"]
    assert [float(v) for v in pick(rows, "share", group="active_opt_bound", **cell)] == [3 / 5] * 2
    assert [float(v) for v in pick(rows, "share_correct_end", group="active_opt_bound", **cell)] == [
        2 / 5] * 2
    assert {r["group"] for r in rows if r["share_correct_end"]} == {"active_opt_bound"}


def test_inheritance_splits_the_equal_coordinates_by_the_bound(parts):
    rows = read(parts / "inheritance_by_bin__aligned3.csv")
    # By hand, of the inactive coordinates 0, 2, 3, 5: equal to the parent's in the interior 3, 0, 0, 0, 1 at
    # t = 3..7, and at a bound 0, 1, 4, 2, 2.
    expected = {"share_equal": 13 / 20, "share_equal_interior": 4 / 20, "share_equal_bound": 9 / 20}
    for quantity, value in expected.items():
        assert [float(v) for v in pick(rows, "median", method=AA, group="inactive", quantity=quantity)] == [
            pytest.approx(value)]
    note = tier_a.NOTES["inheritance_by_bin"]
    assert "share_equal 0.43" in note and "0.58" in note
    assert "only share_equal_interior is evidence of inheritance" in note


def test_model_groups_leave_out_an_iteration_without_a_fit(parts):
    rows = read(parts / "boundary_per_run__aligned3.csv")
    counts = pick(rows, "n_iterations", method=DSP, group="model_active", band=0.0)
    assert counts == ["4", "5"]  # the fit of seed 0 at t = 5 failed
    assert pick(rows, "seed", method=SOBOL, group="model_active") == []
    by_t = read(parts / "boundary_by_t__aligned3.csv")
    # By hand: at t = 7 the model holds coordinates 0, 1 and 4 active, and only x_0 is at a bound.
    assert [float(v) for v in pick(by_t, "median", method=AA, group="model_active", band=0.0, t=7,
                                   quantity="share")] == [1 / 3]


def test_faces_are_read_at_the_grid(parts):
    rows = read(parts / "faces_by_t__aligned3.csv")
    assert {r["t"] for r in rows} == {"3", "5", "7"} and {r["n_faces"] for r in rows} == {"4"}
    # By hand: x_1 is at 1, 0, 1 at t = 4, 5, 6 and x_4 at 1 at t = 6.
    assert pick(rows, "median", method=AA, quantity="faces_visited") == ["0.0", "2.0", "3.0"]


def test_otsd_is_read_at_the_grid_in_every_space(parts):
    rows = read(parts / "otsd_by_t__aligned3.csv")
    assert {r["t"] for r in rows} == {"2", "3", "5", "7"}
    assert {r["space"] for r in rows} == {
        "full", "active", "inactive", "model_active", "model_inactive"}
    assert {r["space"] for r in rows if r["method"] == SOBOL} == {"full", "active", "inactive"}


def test_otsd_ratios_use_the_sobol_run_in_the_methods_own_projection(root):
    runs = {m: common.load_run(root / "aligned3" / m / "seed00") for m in fixture.METHODS}
    columns = {AA: [0, 1, 4], DSP: [2, 3, 5]}
    cases = [tier_a.Case(runs[SOBOL], {}, {})]
    for method, own in columns.items():
        mask = np.zeros((fixture.T, fixture.D), dtype=bool)
        mask[3:7] = True  # only the last iteration's mask counts
        mask[7, own] = True
        cases.append(tier_a.Case(runs[method], {}, {"model_active": mask}))
    rows = [r for case in cases for r in tier_a.run_rows(case, None, GRID)["otsd"]]
    table = tier_a.otsd_by_t(cases, rows, GRID)
    for method, own in columns.items():
        (ratio,) = [r["median"] for r in table if (r["method"], r["space"], r["t"], r["quantity"])
                    == (method, "model_active", 7, "ratio_to_sobol")]
        tours = [otsd_path(runs[m].X[:, own])[7] for m in (method, SOBOL)]
        assert ratio == pytest.approx(tours[0] / tours[1])


def test_regret_has_the_raw_median_at_the_last_iteration(parts):
    rows = read(parts / "regret__aligned3.csv")
    assert [float(v) for v in pick(rows, "median_regret", method=AA, t=7)] == pytest.approx([0.2] * 2)
    assert set(pick(rows, "median_regret", method=AA, t=5)) == {""}
    assert float(pick(rows, "z", method=AA, t=7, seed=0)[0]) == pytest.approx(math.log10(0.2))


def test_draw_based_tables_carry_the_share_of_fits_that_passed(parts):
    for name in ("trajectory_by_t", "contraction_by_t"):
        rows = read(parts / f"{name}__aligned3.csv")
        assert {r["t"] for r in rows} <= {"3", "5", "7"}
        shares = pick(rows, "median", method=AA, quantity="share_fits_ok")
        assert shares and set(shares) == {"0.0"}
    rows = read(parts / "trajectory_by_t__aligned3.csv")
    assert set(pick(rows, "median", method=DSP, quantity="share_fits_ok")) == {"1.0"}


def test_no_local_scale_is_compared_with_its_prior_on_a_model_group(parts):
    rows = read(parts / "contraction_by_t__aligned3.csv")
    sites = {}
    for r in rows:
        sites.setdefault(r["group"], set()).add(r["site"])
    both = {"kernel_ell", "_a_sq"}
    assert sites == {"active": both, "inactive": both, "active_opt_bound": both,
                     "active_opt_interior": both, "model_active": {"kernel_ell"},
                     "model_inactive": {"kernel_ell"}}
    assert {r["quantity"] for r in rows} == {"contraction", "ks", "shift", "within_sd", "share_fits_ok"}


def test_the_pairs_of_the_objective_give_groups(root):
    run = common.load_run(root / "aligned3" / AA / "seed00")
    case = tier_a.synthetic_case(run, REPO, lambda run, repo: (fixture.x_star(0), ((1, 0),)))
    assert np.flatnonzero(case.groups["active_paired"]).tolist() == [1]
    assert np.flatnonzero(case.groups["active_unpaired"]).tolist() == [4]


# --- cross-checks of tables ---


def test_crosschecks_on_the_fixture(parts):
    rows = {(r["check"], r["scope"]): r for r in read(parts / "crosschecks__aligned3.csv")}
    assert list(rows) == [
        ("runs_failed", "aligned3"), ("sobol_exact_share_zero", "aligned3"),
        ("otsd_shared_design", "aligned3"),
        ("sobol_otsd_norm_below_one", "aligned3"),
        ("native_median_matches_coords", f"aligned3/{AA}/seed00/t5"),
        ("native_median_matches_coords", f"aligned3/{AA}/seed01/t5"),
        ("lead_inactive_exact_share", f"aligned3/{AA}"),
        ("lead_inactive_exact_share", f"aligned3/{DSP}"),
        ("lead_inactive_exact_share", f"aligned3/{SOBOL}")]
    lead = [r for (check, _), r in rows.items() if check == "lead_inactive_exact_share"]
    assert {r["passed"] for r in rows.values() if r not in lead} == {"1"}
    assert [(float(r["value"]), r["expected"], r["passed"]) for r in lead] == [
        (13 / 20, "0.75-0.78", ""), (7 / 20, "0.25-0.30", ""), (0.0, "0.00", "")]


def test_incumbent_share_needs_ten_seeds(parts):
    rows = [r for r in read(parts / "crosschecks__aligned10.csv")
            if r["check"] == "incumbent_share_aligned10"]
    # The incumbent of both seeds is t = 6, with both active coordinates at a bound.
    assert [(r["scope"], r["value"], r["expected"], r["passed"]) for r in rows] == [
        (f"aligned10/{AA}", "1.0", "0.5", ""), ("aligned10/additive-lengthscale", "", "0.51", "")]


def test_a_failed_check_is_a_row_and_not_an_error(root, tmp_path):
    root = shutil.copytree(root, tmp_path / "runs")
    run_dir = root / "aligned3" / SOBOL / "seed00"
    with np.load(run_dir / "checkpoint.npz") as data:
        arrays = {k: data[k] for k in data.files}
    arrays["X"][4, 2] = 1.0
    np.savez(run_dir / "checkpoint.npz", **arrays)
    edit_rows(run_dir, lambda rows: rows[1].update(x_2="1.0"))
    code = tier_a.main(["tables", "--runs", str(root), "--out", str(tmp_path / "out"),
                        "--repo", str(REPO), "--family", "aligned3", "--smoke"],
                       labels=labels, grid=GRID)
    assert code == 0
    rows = read(tmp_path / "out" / "parts" / "crosschecks__aligned3.csv")
    assert pick(rows, "passed", check="sobol_exact_share_zero") == ["0"]
    assert pick(rows, "value", check="sobol_exact_share_zero") == ["1"]


# --- damaged runs ---


def truncate_sample(run_dir):
    path = run_dir / "samples" / "t006.npz"
    path.write_bytes(path.read_bytes()[:200])


def drop_coords_rows(run_dir):
    path = run_dir / "coords.csv"
    path.write_text("\n".join(path.read_text().splitlines()[:-2]) + "\n")  # i = 4 and 5 at t = 7


@pytest.mark.parametrize("damage, error", [(truncate_sample, "BadZipFile: "),
                                           (drop_coords_rows, "KeyError: ")])
def test_a_damaged_run_is_left_out_of_every_part(root, tmp_path, parts, damage, error):
    root = shutil.copytree(root, tmp_path / "runs")
    run_dir = root / "aligned3" / DSP / "seed01"
    damage(run_dir)
    assert tier_a.main(["tables", "--runs", str(root), "--out", str(tmp_path / "out"), "--repo",
                        str(REPO), "--family", "aligned3"], labels=labels, grid=GRID) == 0
    found = tmp_path / "out" / "parts"
    assert {p.name for p in found.iterdir()} == {
        p.name for p in parts.glob("*__aligned3.csv") if not p.name.startswith("infogain")}

    (row,) = [r for r in read(found / "inventory__aligned3.csv")
              if (r["method"], r["seed"]) == (DSP, "1")]
    assert row["complete"] == "0" and row["found"] == "1"
    assert row["reason"].startswith(error) and str(run_dir) in row["reason"]
    for name in ("boundary_per_run", "regret"):
        rows = read(found / f"{name}__aligned3.csv")
        assert set(pick(rows, "seed", method=DSP)) == {"0"} and set(pick(rows, "seed", method=AA)) == {
            "0", "1"}
    for name in ("boundary_by_t", "inheritance_by_bin", "otsd_by_t", "faces_by_t", "trajectory_by_t"):
        rows = read(found / f"{name}__aligned3.csv")
        assert set(pick(rows, "n_seeds", method=DSP)) == {"1"}
    (check,) = [r for r in read(found / "crosschecks__aligned3.csv") if r["check"] == "runs_failed"]
    assert (check["scope"], check["value"], check["expected"], check["passed"]) == (
        "aligned3", "1", "0", "0")
    assert f"{DSP}/seed01" in check["note"]


@pytest.mark.parametrize("method, t, damage", [
    (DSP, None, drop_coords_rows),  # `infogain` needs no value of this file
    (AA, 4, None),                  # t = 4 is not on the grid of `infogain`
])
def test_both_jobs_drop_the_same_damaged_run(root, tmp_path, method, t, damage):
    root = shutil.copytree(root, tmp_path / "runs")
    run_dir = root / "aligned3" / method / "seed01"
    if damage is None:
        path = run_dir / "samples" / f"t{t:03d}.npz"
        path.write_bytes(path.read_bytes()[:200])
    else:
        damage(run_dir)
    parts = tables(root, tmp_path / "out", "aligned3")
    tier_a.run_infogain(root, tmp_path / "out", "aligned3", grid=GRID)

    other = DSP if method == AA else AA
    fits = read(parts / "infogain_per_fit__aligned3.csv")
    assert set(pick(fits, "seed", method=method)) == {"0"}
    assert set(pick(fits, "seed", method=other)) == {"0", "1"}
    gain = read(parts / "infogain_by_t__aligned3.csv")
    assert set(pick(gain, "n_seeds", method=method)) == {"1"}
    if method == DSP:  # no fit of AA passed
        okfits = read(parts / "infogain_by_t_okfits__aligned3.csv")
        assert set(pick(okfits, "n_seeds", method=method)) == {"1"}
    failed = [[r for r in read(parts / f"crosschecks__aligned3{job}.csv") if r["check"] == "runs_failed"]
              for job in ("", "__infogain")]
    assert failed[0] == failed[1]  # the note, with the run and the reason, included
    ((row,), _) = failed
    assert (row["value"], row["passed"]) == ("1", "0") and f"{method}/seed01" in row["note"]


def test_a_garbled_native_median_drops_the_run_and_the_checks_are_written(root, tmp_path):
    root = shutil.copytree(root, tmp_path / "runs")
    path = root / "aligned3" / AA / "seed00" / "coords.csv"
    rows = read(path)
    (cell,) = [r for r in rows if (r["t"], r["i"]) == ("5", "2")]
    cell["native_median"] = "0.0\x000l"
    common.write_csv(path, rows)
    checks = read(tables(root, tmp_path / "out", "aligned3") / "crosschecks__aligned3.csv")
    assert pick(checks, "scope", check="native_median_matches_coords") == [f"aligned3/{AA}/seed01/t5"]
    assert pick(checks, "value", check="runs_failed") == ["1"]


def test_draws_of_the_wrong_width_drop_the_run(root, tmp_path):
    root = shutil.copytree(root, tmp_path / "runs")
    path = root / "aligned3" / AA / "seed00" / "samples" / "t005.npz"
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files}
    np.savez(path, **{**arrays, "a_sq": arrays["a_sq"][:, :2]})  # |S| columns, as only oracle_S has
    checks = read(tables(root, tmp_path / "out", "aligned3") / "crosschecks__aligned3.csv")
    (note,) = pick(checks, "note", check="runs_failed")
    assert f"{AA}/seed00" in note and "a_sq has 2 columns at t = 5" in note


def test_a_damaged_dsp_map_run_does_not_enter_the_dominant_split(bench, tmp_path):
    bench = shutil.copytree(bench, tmp_path / "runs")
    truncate_sample(bench / "rover" / DSP / "seed02")
    dominant = read(tables(bench, tmp_path / "out", "rover") / "dominant__rover.csv")
    assert [name for name in dominant[0] if name.startswith("secondary")] == [
        "secondary_seed00", "secondary_seed01", "secondary_seed03", "secondary_seed04"]


def test_infogain_leaves_out_a_damaged_run(root, tmp_path):
    root = shutil.copytree(root, tmp_path / "runs")
    path = root / "aligned3" / DSP / "seed01" / "samples" / "t007.npz"
    path.write_bytes(path.read_bytes()[:200])
    tier_a.run_infogain(root, tmp_path / "out", "aligned3", grid=GRID)
    found = tmp_path / "out" / "parts"
    fits = read(found / "infogain_per_fit__aligned3.csv")
    assert {(r["method"], r["seed"]) for r in fits} == {(AA, "0"), (AA, "1"), (DSP, "0")}
    (check,) = [r for r in read(found / "crosschecks__aligned3__infogain.csv")
                if r["check"] == "runs_failed"]
    assert (check["value"], check["passed"]) == ("1", "0") and "BadZipFile" in check["note"]


@pytest.mark.parametrize("command", ["tables", "infogain"])
def test_a_job_without_a_single_usable_run_fails(root, tmp_path, command):
    def code(runs, out):
        return tier_a.main([command, "--runs", str(runs), "--out", str(out), "--repo", str(REPO),
                            "--family", "aligned3"], labels=labels, grid=GRID)

    root = shutil.copytree(root, tmp_path / "runs")
    runs = sorted((root / "aligned3").glob("*/seed*"))
    for run_dir in runs[1:]:  # refused on loading
        (run_dir / "checkpoint.npz").write_bytes(b"")
    assert runs[0].parent.name == AA and code(root, tmp_path / "one") == 0
    truncate_sample(runs[0])  # accepted on loading, and damaged all the same
    assert code(root, tmp_path / "none") == 1
    # What the job knows is written before it fails.
    name = "crosschecks__aligned3" + ("" if command == "tables" else "__infogain")
    assert pick(read(tmp_path / "none" / "parts" / f"{name}.csv"), "value", check="runs_failed") == ["1"]
    if command == "tables":
        inventory = read(tmp_path / "none" / "parts" / "inventory__aligned3.csv")
        assert set(pick(inventory, "complete")) == {"0"}
    assert code(tmp_path / "empty", tmp_path / "nothing") == 1  # a root without any run


# --- refused runs, smoke ---


def test_refused_runs_and_smoke(root, tmp_path):
    root = shutil.copytree(root, tmp_path / "runs")
    edit_manifest(root / "aligned3" / AA / "seed00", alpha=0.5)
    checkpoint = root / "aligned3" / DSP / "seed00" / "checkpoint.npz"
    checkpoint.write_bytes(checkpoint.read_bytes()[:200])
    parts = tables(root, tmp_path / "out", "aligned3", smoke=True)
    rows = read(parts / "inventory__aligned3.csv")
    assert [(r["method"], r["seed"], r["complete"]) for r in rows] == [
        (AA, "0", "1"), (SOBOL, "0", "1"), (DSP, "0", "0")]
    assert "contraction" in rows[0]["reason"] and "alpha = 0.5" in rows[0]["reason"]
    assert "damaged" in rows[2]["reason"]
    # The run is left out of the contraction only, and a part without rows has no file.
    assert not (parts / "contraction_by_t__aligned3.csv").exists()
    assert {r["method"] for r in read(parts / "trajectory_by_t__aligned3.csv")} == {AA}


def test_a_cell_run_without_coords_has_no_model_groups_and_an_empty_check(root, tmp_path):
    root = shutil.copytree(root, tmp_path / "runs")
    (root / "aligned3" / AA / "seed00" / "coords.csv").unlink()
    parts = tables(root, tmp_path / "out", "aligned3", smoke=True)
    rows = read(parts / "crosschecks__aligned3.csv")
    assert pick(rows, "passed", check="native_median_matches_coords") == [""]
    assert pick(read(parts / "boundary_per_run__aligned3.csv"), "group", method=AA, band=0.0) == [
        "active", "inactive", "active_opt_bound", "active_opt_interior"]


def test_a_part_without_rows_replaces_an_earlier_file(tmp_path):
    path = tmp_path / "parts" / "a__aligned3.csv"
    tier_a.write_table(path, [{"a": 1}])
    assert path.exists()
    tier_a.write_table(path, [])
    assert not path.exists()


def test_the_passed_fits_have_tables_of_their_own(root, tmp_path, parts):
    # No fit of the fixture's AA passes, and then the table has no file.
    assert not (parts / "contraction_by_t_okfits__aligned3.csv").exists()
    root = shutil.copytree(root, tmp_path / "runs")
    set_statuses(root / "aligned3" / AA / "seed00", ["ok", "ok", "excluded", "excluded", "excluded"])
    rows = read(tables(root, tmp_path / "out", "aligned3") / "contraction_by_t_okfits__aligned3.csv")
    assert set(rows[0]) == {"family", "method", "group", "site", "t"} | SUMMARY
    assert {r["t"] for r in rows} == {"3", "5"}  # the window of t = 7 holds no passed fit
    assert {r["n_seeds"] for r in rows} == {"1"}
    assert set(pick(rows, "median", quantity="share_fits_ok")) == {"1.0"}
    assert {r["group"] for r in rows if r["site"] == "_a_sq"} == {
        "active", "inactive", "active_opt_bound", "active_opt_interior"}

    gain = read(parts / "infogain_by_t_okfits__aligned3.csv")
    assert {r["method"] for r in gain} == {DSP}
    assert set(pick(gain, "median", quantity="share_fits_ok")) == {"1.0"}


def test_every_table_the_driver_can_write_has_a_note(root, bench, tmp_path, monkeypatch):
    written, write = set(), tier_a.write_table

    def record(path, rows):
        written.add(path.stem.split("__")[0])  # also for a table without rows
        write(path, rows)

    monkeypatch.setattr(tier_a, "write_table", record)
    tables(root, tmp_path, "aligned3", smoke=True)
    tables(bench, tmp_path, "rover", smoke=True)
    tier_a.run_infogain(root, tmp_path, "aligned3", smoke=True, grid=GRID)
    tier_a.run_merge(tmp_path, REPO, runs=[root])
    assert {"contraction_by_t_okfits", "infogain_by_t_okfits", "dominant", "size_contrast"} <= written
    assert written - {"notes"} == set(tier_a.NOTES)


# --- tables on a Bencher task ---


def test_tables_on_a_bencher_task(bench, tmp_path):
    parts = tables(bench, tmp_path, "rover")
    assert {p.name for p in parts.iterdir()} == {f"{name}__rover.csv" for name in (
        "inventory", "boundary_by_t", "boundary_per_run", "inheritance_by_bin", "otsd_by_t",
        "sampler_per_fit", "sampler_by_bin", "trajectory_by_t", "contraction_by_t", "crosschecks",
        "dominant")}
    assert len(read(parts / "inventory__rover.csv")) == 6 * 5

    dominant = read(parts / "dominant__rover.csv")
    # By hand: the best tenth of 8 points is one, t = 7, where dsp_map has x_1 and x_2 at a bound.
    assert [r["dominant"] for r in dominant] == ["1", "0", "0", "1", "1", "1"]
    assert [r["secondary_seed03"] for r in dominant] == ["0", "1", "1", "0", "0", "0"]

    everywhere = {"all", "dominant", "secondary", "model_active", "model_inactive"}
    for name in ("boundary_by_t", "boundary_per_run", "inheritance_by_bin", "trajectory_by_t"):
        assert {r["group"] for r in read(parts / f"{name}__rover.csv")} - {""} == everywhere
    assert {r["space"] for r in read(parts / "otsd_by_t__rover.csv")} == (
        everywhere - {"all"} | {"full"})
    contraction = read(parts / "contraction_by_t__rover.csv")
    assert {r["group"] for r in contraction if r["site"] == "_a_sq"} == {"dominant", "secondary"}
    assert {r["group"] for r in contraction if r["site"] == "kernel_ell"} == everywhere
    checks = read(parts / "crosschecks__rover.csv")
    assert {r["check"] for r in checks} == {
        "runs_failed", "sobol_exact_share_zero", "otsd_shared_design", "sobol_otsd_norm_below_one",
        "native_median_matches_coords"}
    assert {r["passed"] for r in checks} == {"1"}


def test_smoke_on_a_bencher_task_takes_the_split_of_its_one_run(bench, tmp_path):
    parts = tables(bench, tmp_path, "rover", smoke=True)
    dominant = read(parts / "dominant__rover.csv")
    assert [r["dominant"] for r in dominant] == ["1", "0", "0", "1", "1", "1"]
    assert "secondary_seed01" not in dominant[0]


# --- infogain ---


def test_infogain_parts(parts):
    fits = read(parts / "infogain_per_fit__aligned3.csv")
    # AA has three fits per seed; that of dsp_map, seed 0, at t = 5 failed.
    assert [(r["method"], r["seed"], r["t"]) for r in fits] == [
        *((AA, s, t) for s in "01" for t in "357"), (DSP, "0", "3"), (DSP, "0", "7"),
        *((DSP, "1", t) for t in "357")]
    assert all(0 < float(r["ratio"]) <= 1 for r in fits)
    table = read(parts / "infogain_by_t__aligned3.csv")
    assert set(table[0]) == {"family", "method", "t"} | SUMMARY
    assert {r["quantity"] for r in table} == {
        "ratio", "ig", "ceiling", "offdiag_sd_over_mean_diag", "share_fits_ok"}
    checks = read(parts / "crosschecks__aligned3__infogain.csv")
    assert [(r["check"], r["passed"]) for r in checks] == [
        ("runs_failed", "1"), ("kernel_diag_matches", "1"), ("infogain_linalg_failures", "1")]


def test_infogain_smoke_covers_both_amplitude_cells(root, tmp_path):
    root = shutil.copytree(root, tmp_path / "runs")
    run_dir = shutil.copytree(root / "aligned3" / AA / "seed00",
                              root / "aligned3" / "product-amplitude" / "seed00")
    edit_manifest(run_dir, method="product/amplitude")
    tier_a.run_infogain(root, tmp_path / "out", "aligned3", smoke=True, grid=GRID)
    fits = read(tmp_path / "out" / "parts" / "infogain_per_fit__aligned3.csv")
    assert [(r["method"], r["seed"], r["t"]) for r in fits] == [
        (method, "0", t) for method in (AA, "product-amplitude") for t in "37"]


def test_infogain_smoke_records_a_fit_whose_matrix_is_indefinite(root, tmp_path, monkeypatch):
    import infogain

    compute = infogain.info_gain

    def fail_at_7(K, noise):
        if len(K) == 7:
            raise np.linalg.LinAlgError("not positive definite")
        return compute(K, noise)

    monkeypatch.setattr(infogain, "info_gain", fail_at_7)
    tier_a.run_infogain(root, tmp_path, "aligned3", smoke=True, grid=GRID)
    fits = read(tmp_path / "parts" / "infogain_per_fit__aligned3.csv")
    assert [(r["method"], r["seed"], r["t"]) for r in fits] == [(AA, "0", "3")]
    (row,) = [r for r in read(tmp_path / "parts" / "crosschecks__aligned3__infogain.csv")
              if r["check"] == "infogain_linalg_failures"]
    assert (row["value"], row["passed"], row["note"]) == ("1", "0", f"{AA}/seed00/t7")


# --- merge ---


def test_merge_concatenates_the_families(out, root):
    tier_a.run_merge(out, REPO, runs=[root])
    merged = out / "tables"
    rows = read(merged / "boundary_per_run.csv")
    assert list(dict.fromkeys(r["family"] for r in rows)) == ["aligned3", "aligned10"]
    assert len(rows) == sum(len(read(out / "parts" / f"boundary_per_run__{family}.csv"))
                            for family in fixture.FAMILIES)
    (fits,) = read(merged / "sampler_all_fits.csv")
    assert (fits["method"], fits["n_fits"], fits["share_excluded"]) == (AA, "20", "1.0")
    contrast = read(merged / "size_contrast.csv")
    assert {(r["kind"], r["method"]) for r in contrast} == {("size", m) for m in fixture.METHODS}
    pointer = json.loads((merged / "r2d2_pointer.json").read_text())
    assert (REPO / pointer["report"]).exists()
    notes = {r["table"]: r["note"] for r in read(merged / "notes.csv")}
    assert set(notes) == {p.stem for p in merged.glob("*.csv")} - {"notes"}
    assert all("xploratory" in note for note in notes.values())

    checks = read(merged / "crosschecks.csv")
    assert pick(checks, "scope", check="kernel_diag_matches") == [f"aligned3/{AA}/seed00/t5"]
    for check in ("diagnostics_table", "final_regret_table", "inventory_complete"):
        assert set(pick(checks, "passed", check=check)) == {""}
        assert all(pick(checks, "note", check=check))
    assert pick(checks, "value", check="inventory_complete") == ["12", "0"]
    tier_a.run_merge(out, REPO, runs=[root])  # a second merge starts from the parts again
    assert len(read(merged / "crosschecks.csv")) == len(checks)


def test_merge_without_parts_is_an_error(root, tmp_path):
    with pytest.raises(FileNotFoundError):
        tier_a.run_merge(tmp_path, REPO, runs=[root])
    assert list(tmp_path.iterdir()) == []


def test_diagnostics_check_judges_the_whole_campaign_only():
    def fits(n_pl=14400, **changed):
        return [{"method": AA, "n_fits": 14400, "share_excluded": 1.0, "median_r_hat_max": 1.5113,
                 "median_n_eff_min": 5.94, "share_at_cap": 0.9971, **changed},
                {"method": "product-lengthscale", "n_fits": n_pl, "share_excluded": 0.5124,
                 "median_r_hat_max": 1.0946, "median_n_eff_min": 23.87, "share_at_cap": 0.9493}]

    assert [r["passed"] for r in tier_a.diagnostics_checks(fits())] == [1] * 8
    # Half a unit of the last printed digit is the tolerance.
    changed = tier_a.diagnostics_checks(fits(median_r_hat_max=1.5118, share_at_cap=0.9964))
    assert [r["passed"] for r in changed] == [1, 0, 1, 0, 1, 1, 1, 1]
    for rows in (tier_a.diagnostics_checks(fits(n_pl=14399)), tier_a.diagnostics_checks(fits()[:1])):
        assert {r["passed"] for r in rows} == {""}
    assert "14399 fits" in tier_a.diagnostics_checks(fits(n_pl=14399))[-1]["note"]


def test_diagnostics_are_those_the_thesis_table_prints():
    text = (REPO / "docs/thesis/tables/study_diagnostics_cost.tex").read_text()
    for method, columns in tier_a.DIAGNOSTICS.items():
        (line,) = [line for line in text.splitlines()
                   if line.startswith(f"{common.SHORT[method]} & half-Cauchy & 14400 &")]
        cells = [cell.strip() for cell in line.removesuffix(r"\\").split("&")]
        assert [float(cells[i]) for i in (3, 4, 5, 7)] == list(columns.values())


def test_final_regret_table_is_read_by_its_header():
    table = tier_a.final_regret_table(REPO)
    assert table["aligned3", AA] == 0.0003 and table["aligned10", "product-lengthscale"] == 0.2887
    assert table["aligned10", AA] == 0.0273  # half-Cauchy, not the 0.0456 of R2-D2; set in bold
    assert table["interaction_g0.25", "oracle_S"] == 0.0119
    assert len(table) == 8 * 7


def test_final_regret_check():
    def rows(family, method, median, n_seeds=10):
        return [{"family": family, "method": method, "seed": s, "t": 199, "z": 0.0,
                 "median_regret": median} for s in range(n_seeds)]

    regret = [*rows("aligned3", AA, 0.000312), *rows("aligned10", AA, 0.0281),
              *rows("aligned10", DSP, 0.2815, n_seeds=1), *rows("decoupled", AA, 9.0)]
    checks = {r["scope"]: r["passed"] for r in tier_a.final_regret_checks(regret, REPO)}
    assert checks == {f"aligned3/{AA}": 1, f"aligned10/{AA}": 0, f"aligned10/{DSP}": ""}


def test_inventory_check():
    def rows(families, methods, seeds, complete=1):
        return [{"family": f, "method": m, "seed": s, "expected": 1, "complete": complete}
                for f in families for m in methods for s in range(seeds)]

    methods = common.CELL_DIRS + common.REFERENCE_DIRS
    inventory = rows(common.FAMILIES, methods, 10)
    bench = rows(common.BENCH_TASKS, tier_a.BENCH_METHODS, 5)
    checks = tier_a.inventory_checks(inventory + bench)
    assert [(r["value"], r["expected"], r["passed"]) for r in checks] == [(560, 560, 1), (90, 90, 1)]
    checks = tier_a.inventory_checks([{**inventory[0], "complete": 0}, *inventory[1:], *bench[1:]])
    assert [(r["value"], r["passed"]) for r in checks] == [(559, 0), (89, "")]


@pytest.mark.parametrize("damage", [
    lambda text: text.replace("family &", "Family &"),  # no header row
    lambda text: text.replace("0.0273", "0.0273$^*$"),  # not a number
    lambda text: text.replace("0.2887 & ", ""),         # a column short
])
def test_merge_survives_a_thesis_table_it_cannot_read(out, root, tmp_path, damage):
    out = shutil.copytree(out, tmp_path / "out")
    repo = tmp_path / "repo"
    (repo / "docs/thesis/tables").mkdir(parents=True)
    text = (REPO / tier_a.FINAL_REGRET).read_text()
    assert damage(text) != text
    (repo / tier_a.FINAL_REGRET).write_text(damage(text))
    tier_a.run_merge(out, repo, runs=[root])
    (row,) = [r for r in read(out / "tables" / "crosschecks.csv") if r["check"] == "final_regret_table"]
    assert row["passed"] == ""
    assert "ValueError" in row["note"] or "StopIteration" in row["note"]
    assert (out / "tables" / "boundary_per_run.csv").exists()


def test_notes_say_which_rows_depend_on_the_draws():
    for name in ("boundary_by_t", "boundary_per_run", "inheritance_by_bin", "otsd_by_t"):
        assert "model_active and model_inactive depend on the draws the loop used" in tier_a.NOTES[name]
        assert "1 minus share_excluded in sampler_all_fits" in tier_a.NOTES[name]
