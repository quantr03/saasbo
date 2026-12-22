"""Tests of `acq_tables.py` on hand-made replay records beside the runs tree of `fixture.py`.

No optimizer runs here and torch is not loaded: a record is written with the keys and columns of
`experiments/acq_replay.py`, from the numbers below. D = 6 and S = (1, 4), so the inactive coordinates
are 0, 2, 3, 5; on seed 0 the optimum of coordinate 1 is at a bound and that of coordinate 4 is not.

The record `arrays()`, five restarts and three draws:

- Every restart starts at 0.5 in every coordinate, except that restart 4 starts at 1.0 in coordinate 5
  and stays there. Coordinate 0 ends at 1.0 and coordinate 2 at 0.25 in restarts 0, 1, 2, and coordinate
  3 moves by 5e-7 in restart 0, which is under the threshold. Coordinate 1 ends at 0.0 in all five
  restarts and coordinate 4 at 0.625 in restart 0.
- The gradients at the starts are (0, 0, 0, -1, 4) times 1, 10, 2, 4, 20, 8 for coordinates 0..5, so
  their mean absolute values over the restarts are these factors; at the ends, a tenth of that.
- The draws' shares of the improvement are 0.5, 0.25, 0.25. Times the draws' gradients at the stored
  query they are, for coordinates 0..5,

      draw 0    1     3    -1    0    -2    -0.5
      draw 1    0     0    -1    0    -1    -3.5
      draw 2    0     3    -2    0     0     0
      sum       1     6    -4    0    -3    -4
      largest   1    1/2   1/2  none  2/3   7/8   (its absolute value over the sum of these)

- The stored query is (1, 1, 0, 0, 0.5, 1), row t = 4 of the fixture's `additive-amplitude`, seed 0.
"""
from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(HERE)]

import acq_tables  # noqa: E402
import common  # noqa: E402
import fixture  # noqa: E402

AA, DSP, ORACLE = "additive-amplitude", "dsp_map", "oracle_S"
TS = (4, 7)
INACTIVE = [0, 2, 3, 5]
X_STORED = np.array([1.0, 1.0, 0.0, 0.0, 0.5, 1.0])
WEIGHT = np.array([0.5, 0.25, 0.25])
WEIGHTED = np.array([[1.0, 3.0, -1.0, 0.0, -2.0, -0.5],
                     [0.0, 0.0, -1.0, 0.0, -1.0, -3.5],
                     [0.0, 3.0, -2.0, 0.0, 0.0, 0.0]])


def arrays(**changes):
    start = np.full((5, 6), 0.5)
    start[4, 5] = 1.0
    end = start.copy()
    end[:3, 0], end[:3, 2], end[:, 1] = 1.0, 0.25, 0.0
    end[0, 3], end[0, 4] = 0.5 + 5e-7, 0.625
    grad = np.outer([0.0, 0.0, 0.0, -1.0, 4.0], [1.0, 10.0, 2.0, 4.0, 20.0, 8.0])
    return {
        "pool_kind": np.array(["sobol", "raasp", "perturb_all", "raasp", "sobol", "raasp", "perturb_all"]),
        "start_idx": np.array([1, 3, 5, 2, 6]), "start_X": start, "end_X": end,
        "nit": np.array([10, 20, 30, 40, 200]), "winner": np.int64(3), "x_stored": X_STORED,
        "reproduced": np.bool_(False), "grad_start": grad, "grad_end": grad / 10,
        "grad_stored": WEIGHTED.sum(axis=0), "grad_stored_by_draw": WEIGHTED / WEIGHT[:, None],
        "ei_weight": WEIGHT, "n_pools": np.int64(2), "config_hash": "fixture", **changes}


def moved(n):
    """The changes to a record in which `n` of the 20 inactive pairs move, by 0.25."""
    start = np.full((5, 6), 0.5)
    end = start.copy()
    for k in range(n):
        end[k % 5, INACTIVE[k // 5]] = 0.75
    return {"start_X": start, "end_X": end}


def write_record(root, family, method, seed, t, record=None, **row):
    """One t of a replayed run: its npz, and its row appended to `acq_replay.csv`."""
    record = arrays() if record is None else record
    folder = Path(root) / family / method / f"seed{seed:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f"t{t:03d}.npz", **record)
    row = {
        "t": t, "n": t, "method": method.replace("additive-", "additive/"), "family": family, "seed": seed,
        "device": "cpu", "source_device": "cpu", "reproduced": bool(record["reproduced"]),
        "max_abs_diff": 0.5, "val_stored": -2.0, "logged_acq_value": -2.0, "acq_value_diff": 0.0,
        "winner_kind": record["pool_kind"][record["start_idx"][record["winner"]]],
        "n_sobol": 2, "n_perturb_all": 2, "n_raasp": 3,
        **{f"nit_{i}": n for i, n in enumerate(record["nit"])}, "wall_s": 12.5,
        "config_hash": "fixture", "code_commit": "abc", **row}
    table = folder / "acq_replay.csv"
    new = not table.exists()
    with table.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)
    return folder


def labels(run, repo):
    return fixture.x_star(run.seed), ()


def make_tables(replays, runs, out, *options, ts=TS, labels=labels):
    argv = ["--replays", str(replays), "--runs", str(runs), "--repo", str(REPO), "--out", str(out), *options]
    assert acq_tables.main(argv, labels=labels, ts=ts) == 0
    return Path(out) / "tables"


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def pick(rows, column, **where):
    return [r[column] for r in rows if all(r[k] == str(v) for k, v in where.items())]


def one(rows, column="median", **where):
    found = pick(rows, column, **where)
    assert len(found) == 1, (where, found)
    return float(found[0])


def rewrite_coords(run_dir, change):
    rows = read(run_dir / "coords.csv")
    for row in rows:
        change(row)
    common.write_csv(run_dir / "coords.csv", rows)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """The fixture's runs, an `oracle_S` run made from the `dsp_map` one, and, at t = 7 of one run, a
    relevance in the opposite order of the record's gradients."""
    root = fixture.build(tmp_path_factory.mktemp("shared") / "runs")
    oracle = root / "aligned3" / ORACLE / "seed00"
    shutil.copytree(root / "aligned10" / DSP / "seed00", oracle)
    manifest = json.loads((oracle / "manifest.json").read_text())
    manifest.update(family="aligned3", method=ORACLE)
    manifest["objective"].update(family="aligned3")
    (oracle / "manifest.json").write_text(json.dumps(manifest))

    def reverse(row):
        if row["t"] == "7":
            row["native_median"] = 10 - abs(WEIGHTED.sum(axis=0)[int(row["i"])])
    rewrite_coords(root / "aligned3" / AA / "seed00", reverse)
    return root


@pytest.fixture(scope="module")
def tables(runs, tmp_path_factory):
    """Seed 0 of aligned3 has t = 4 (6 of the 20 inactive pairs moved) and t = 7 (2 of 20, and a stored
    query without a coordinate at a bound); seed 1 has t = 4 alone (10 of 20), and it is reproduced."""
    replays = tmp_path_factory.mktemp("replays")
    write_record(replays, "aligned3", AA, 0, 4)
    write_record(replays, "aligned3", AA, 0, 7, arrays(**moved(2), x_stored=np.full(6, 0.5)),
                 winner_kind="sobol")
    write_record(replays, "aligned3", AA, 1, 4, arrays(**moved(10), reproduced=np.bool_(True)))
    write_record(replays, "aligned10", AA, 0, 4)
    return make_tables(replays, runs, tmp_path_factory.mktemp("out"))


@pytest.fixture(scope="module")
def alone(tables):
    """The rows at t = 4 of aligned10, which has one seed: each median is that replay's number."""
    rows = [row for row in read(tables / "acq_by_group.csv")
            if (row["family"], row["t"]) == ("aligned10", "4")]
    assert {row["n_seeds"] for row in rows} == {"1"}
    return rows


# --- per replay and group ---


@pytest.mark.parametrize("quantity, by_group", [
    # inactive: 3 * 0.5 + 3 * 0.25 + 5e-7 over 20 pairs; active: 5 * 0.5 + 0.125 over 10.
    ("displacement", {"inactive": (2.25 + 5e-7) / 20, "active": 0.2625, "active_opt_bound": 0.5,
                      "active_opt_interior": 0.025, "model_active": 0.2625}),
    ("share_moved", {"inactive": 6 / 20, "active": 6 / 10, "active_opt_bound": 1.0,
                     "active_opt_interior": 1 / 5, "model_inactive": 6 / 20}),
    # Coordinate 5 of restart 4 ends at 1.0, where it started.
    ("share_moved_to_bound", {"inactive": 3 / 20, "active": 5 / 10, "active_opt_bound": 1.0,
                              "active_opt_interior": 0.0}),
    # The medians of (1, 2, 4, 8) and of (10, 20).
    ("grad_start", {"inactive": 3.0, "active": 15.0, "active_opt_interior": 20.0}),
    ("grad_end", {"inactive": 0.3, "active": 1.5}),
    # The medians of (1, 4, 0, 4) and of (6, 3).
    ("grad_stored", {"inactive": 2.5, "active": 4.5}),
    # The medians of (1, 1/2, 7/8), without coordinate 3, and of (1/2, 2/3).
    ("top_draw_share", {"inactive": 0.875, "active": 7 / 12}),
    # Coordinates 0 (at 1, gradient 1) and 2 (at 0, gradient -4) point outward; 3 (0) and 5 (-4 at 1) do not.
    ("outward_at_bound", {"inactive": 2 / 4, "active": 1.0}),
    ("n_at_bound", {"inactive": 4, "active": 1, "active_opt_interior": 0}),
])
def test_quantity_per_group(alone, quantity, by_group):
    for group, expected in by_group.items():
        assert one(alone, quantity=quantity, group=group) == pytest.approx(expected, rel=1e-12), group


def test_a_share_without_a_coordinate_at_a_bound_has_no_row(alone):
    assert pick(alone, "median", quantity="outward_at_bound", group="active_opt_interior") == []


def test_the_model_groups_are_those_of_the_replayed_iteration(tables):
    # At t = 7 the fixture's model also holds coordinate 0 active, where both moves of that record are.
    rows = read(tables / "acq_by_group.csv")
    where = dict(family="aligned3", t=7, quantity="share_moved")
    assert one(rows, group="model_active", **where) == pytest.approx(2 / 15)
    assert one(rows, group="active", **where) == 0


def test_the_paired_groups_are_there_with_interaction_pairs(runs, tmp_path):
    write_record(tmp_path / "replays", "aligned3", AA, 0, 4)
    rows = read(make_tables(tmp_path / "replays", runs, tmp_path / "out",
                            labels=lambda run, repo: (fixture.x_star(run.seed), ((1, 3),)))
                / "acq_by_group.csv")
    where = dict(quantity="share_moved", t=4)
    assert one(rows, group="active_paired", **where) == 1.0
    assert one(rows, group="active_unpaired", **where) == pytest.approx(0.2)


# --- per replay ---


def test_per_replay_columns(tables):
    rows = read(tables / "acq_per_replay.csv")
    assert [(r["family"], r["method"], r["seed"], r["t"]) for r in rows] == [
        ("aligned3", AA, "0", "4"), ("aligned3", AA, "0", "7"), ("aligned3", AA, "1", "4"),
        ("aligned10", AA, "0", "4")]
    row = rows[0]
    expected = {"nit_mean": 60.0, "nit_max": 200, "winner_kind": "perturb_all", "start_sobol": 0.0,
                "start_perturb_all": 0.4, "start_raasp": 0.6, "reproduced": 0, "reproduced_any": 0,
                "n_pools": 2, "acq_value_diff": 0.0, "wall_s": 12.5, "device": "cpu",
                "source_device": "cpu", "code_commit": "abc", "share_fits_ok": 0.0}
    for column, value in expected.items():
        assert row[column] == value if isinstance(value, str) else float(row[column]) == value, column


def test_spearman_of_gradient_and_relevance(tables):
    # |gradient| (1, 6, 4, 0, 3, 4) has the ranks (2, 6, 4.5, 1, 3, 4.5), and the relevance, which has one
    # value on S and a lower one off it, (2.5, 5.5, 2.5, 2.5, 5.5, 2.5): 6 / sqrt(17 * 12).
    # At t = 7 the relevance runs against the gradient.
    rows = read(tables / "acq_per_replay.csv")
    where = dict(family="aligned3", seed=0)
    assert one(rows, "spearman_grad_relevance", t=4, **where) == pytest.approx(6 / math.sqrt(204))
    assert one(rows, "spearman_grad_relevance", t=7, **where) == pytest.approx(-1)


def test_spearman_is_nan_without_one_relevance_per_coordinate_or_without_variation():
    grad = np.arange(6.0)
    assert acq_tables.spearman(grad, grad**3) == pytest.approx(1)
    assert math.isnan(acq_tables.spearman(grad, np.ones(2)))  # |S| entries
    assert math.isnan(acq_tables.spearman(grad, None))
    assert math.isnan(acq_tables.spearman(grad, np.ones(6)))


def test_reproduced_any_needs_one_restart_that_ends_at_the_query_in_every_coordinate():
    def any_of(ends):
        return acq_tables.reproduced_any(arrays(end_X=np.array(ends)))
    far = X_STORED + 0.25
    near, off = X_STORED + 5e-7, X_STORED + [0, 0, 0, 1e-5, 0, 0]
    assert any_of([far, far, near, far, far])
    assert not any_of([far, off, far, far, far])
    # Every coordinate is met by some restart, and no restart meets them all.
    halves = [np.where(np.arange(6) < 3, X_STORED, far), np.where(np.arange(6) < 3, far, X_STORED)]
    assert not any_of([*halves, far, far, far])


# --- over iterations and seeds ---


def test_t_all_is_the_mean_of_a_run_and_then_the_median_over_seeds(tables):
    rows = read(tables / "acq_by_group.csv")
    assert list(rows[0]) == ["family", "method", "t", "group", "quantity", "median", "low", "high", "n_seeds"]
    where = dict(family="aligned3", group="inactive", quantity="share_moved")
    # Seed 0: the mean of 0.3 and 0.1; seed 1: 0.5. Pooled over the three replays it would be 0.3.
    [row] = [row for row in rows if all(row[k] == v for k, v in {**where, "t": "all"}.items())]
    found = [float(row[column]) for column in ("median", "low", "high")]
    assert found == pytest.approx(common.seed_interval(np.array([0.2, 0.5])))
    assert found[0] == pytest.approx(0.35) and row["n_seeds"] == "2"
    assert one(rows, t=4, **where) == pytest.approx(0.4)
    assert (one(rows, t=7, **where), one(rows, "n_seeds", t=7, **where)) == (pytest.approx(0.1), 1)


def test_t_all_leaves_out_an_undefined_iteration(tables):
    # At t = 7 seed 0 has no coordinate at a bound, so its mean is that of t = 4 alone.
    rows = read(tables / "acq_by_group.csv")
    where = dict(family="aligned3", group="inactive", quantity="outward_at_bound")
    assert pick(rows, "median", t=7, **where) == []
    assert (one(rows, t="all", **where), one(rows, "n_seeds", t="all", **where)) == (0.5, 2)


def test_the_scalars_of_a_replay_stand_under_the_group_all(tables):
    rows = read(tables / "acq_by_group.csv")
    where = dict(family="aligned3", group="all", t="all")
    # Seed 0 has the winners perturb_all and sobol, seed 1 perturb_all. At t = 7 of seed 0 three restarts
    # stay at the stored query, though the record is not `reproduced`.
    expected = {"winner_sobol": 0.25, "winner_perturb_all": 0.75, "winner_raasp": 0.0, "nit_mean": 60.0,
                "start_raasp": 0.6, "start_perturb_all": 0.4, "start_sobol": 0.0, "reproduced": 0.5,
                "reproduced_any": 0.25, "share_fits_ok": 0.0,
                "spearman_grad_relevance": (6 / math.sqrt(204) + (6 / math.sqrt(204) - 1) / 2) / 2}
    for quantity, value in expected.items():
        assert one(rows, quantity=quantity, **where) == pytest.approx(value), quantity


def test_the_reproduced_table_holds_the_reproduced_replays_alone(tables):
    rows = read(tables / "acq_by_group_reproduced.csv")
    assert {row["family"] for row in rows} == {"aligned3"} and {row["n_seeds"] for row in rows} == {"1"}
    assert {row["t"] for row in rows} == {"4", "all"}
    assert one(rows, t="all", group="inactive", quantity="share_moved") == 0.5


def test_without_a_reproduced_replay_an_earlier_table_is_removed(runs, tmp_path):
    write_record(tmp_path / "replays", "aligned3", AA, 0, 4)
    stale = tmp_path / "out" / "tables" / "acq_by_group_reproduced.csv"
    common.write_csv(stale, [{"family": "aligned3"}])
    tables = make_tables(tmp_path / "replays", runs, tmp_path / "out")
    assert not stale.exists()
    assert "acq_by_group_reproduced" not in pick(read(tables / "notes_acq.csv"), "table")


def test_the_notes_say_what_a_replay_is(tables):
    notes = {row["table"]: row["note"] for row in read(tables / "notes_acq.csv")}
    assert set(notes) == {"acq_per_replay", "acq_by_group", "acq_by_group_reproduced", "crosschecks_acq",
                          "acq_missing"}
    for name, note in notes.items():
        assert "xploratory" in note and "posterior" not in note.replace("not a posterior", "")
        if name not in ("crosschecks_acq", "acq_missing"):
            assert "the draws the loop used" in note
            assert "one draw of the optimizer's randomness" in note
    assert "each run averages its own reproduced t" in notes["acq_by_group_reproduced"]


# --- refusals ---


@pytest.mark.parametrize("where", ["runs", "replays"])
def test_an_out_inside_the_runs_or_the_replays_is_refused(tmp_path, where):
    for name in ("runs", "replays"):
        (tmp_path / name).mkdir()
    with pytest.raises(ValueError, match="only read"):
        make_tables(tmp_path / "replays", tmp_path / "runs", tmp_path / where / "out")
    assert list((tmp_path / where).iterdir()) == []


@pytest.mark.parametrize("in_the_npz", [True, False])
def test_a_record_of_another_configuration_is_refused(runs, tmp_path, in_the_npz):
    record, row = (arrays(config_hash="other"), {}) if in_the_npz else (arrays(), {"config_hash": "other"})
    write_record(tmp_path / "replays", "aligned3", AA, 0, 4, record, **row)
    with pytest.raises(ValueError, match="config_hash other"):
        make_tables(tmp_path / "replays", runs, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_root_without_records_is_refused(runs, tmp_path):
    with pytest.raises(FileNotFoundError, match="no replay"):
        make_tables(tmp_path / "typo", runs, tmp_path / "out")


# --- the cross-checks ---


def checks_of(runs, tmp_path, *options, ts=TS):
    return read(make_tables(tmp_path / "replays", runs, tmp_path / "out", *options, ts=ts)
                / "crosschecks_acq.csv")


def check(rows, name, **where):
    [row] = [row for row in rows if row["check"] == name and all(row[k] == v for k, v in where.items())]
    return row


def test_the_checks_have_the_columns_of_the_tier_a_checks(tables):
    rows = read(tables / "crosschecks_acq.csv")
    assert list(rows[0]) == ["check", "scope", "value", "expected", "tolerance", "passed", "note"]
    assert [row["check"] for row in rows] == ["acq_value_matches_log", "acq_value_matches_log",
                                              "replays_found", "gradient_identity",
                                              "oracle_gradient_zero_off_S"]


@pytest.mark.parametrize("diff, source_device, passed", [
    # Against a logged -20: relative to 20.
    (1.9e-5, "cpu", "1"), (-2.1e-5, "cpu", "0"), (1.9e-3, "gpu", "1"), (-2.1e-3, "gpu", "0"),
    (math.nan, "cpu", "0"),
])
def test_acq_value_matches_log(runs, tmp_path, diff, source_device, passed):
    write_record(tmp_path / "replays", "aligned3", AA, 0, 4, source_device=source_device)
    write_record(tmp_path / "replays", "aligned3", AA, 0, 7, source_device=source_device,
                 logged_acq_value=-20.0, acq_value_diff=diff)
    rows = checks_of(runs, tmp_path)
    here, other = ("same device", "another device")[::1 if source_device == "cpu" else -1]
    row = check(rows, "acq_value_matches_log", scope=here)
    assert row["passed"] == passed and f"aligned3/{AA}/seed00/t7" in row["note"]
    assert float(row["value"]) == pytest.approx(abs(diff) / 20, nan_ok=True)
    assert check(rows, "acq_value_matches_log", scope=other)["passed"] == ""


def test_a_small_logged_value_is_compared_absolutely(runs, tmp_path):
    write_record(tmp_path / "replays", "aligned3", AA, 0, 4, logged_acq_value=1e-3, acq_value_diff=5e-7)
    row = check(checks_of(runs, tmp_path), "acq_value_matches_log", scope="same device")
    assert float(row["value"]) == 5e-7


def test_a_replay_without_a_logged_value_is_left_out_of_that_check_and_counted(runs, tmp_path):
    write_record(tmp_path / "replays", "aligned3", AA, 0, 4)
    write_record(tmp_path / "replays", "aligned3", AA, 0, 7, logged_acq_value=math.nan,
                 acq_value_diff=math.nan)
    row = check(checks_of(runs, tmp_path), "acq_value_matches_log", scope="same device")
    assert row["passed"] == "1" and "1 replays without a finite logged value" in row["note"]


# The runs of `fixture.build` with a model, and the `oracle_S` run: 9 runs, so 18 (run, t) at two t.
CAMPAIGN = [*((family, method, seed) for family in fixture.FAMILIES for method in (AA, DSP)
              for seed in fixture.SEEDS), ("aligned3", ORACLE, 0)]
GONE = ("aligned10", AA, 1)


@pytest.mark.parametrize("gone, options, found, passed", [
    (None, (), 18, "1"), (GONE, (), 16, "0"), (GONE, ("--subset",), 16, ""), (None, ("--subset",), 18, ""),
])
def test_replays_found_counts_the_runs_without_a_replay_directory(
        runs, tmp_path, gone, options, found, passed):
    for run in CAMPAIGN:
        for t in TS if run != gone else ():
            write_record(tmp_path / "replays", *run, t)
    row = check(checks_of(runs, tmp_path, *options), "replays_found")
    assert (row["value"], row["expected"], row["passed"]) == (str(found), "18", passed)
    assert ("a subset was asked for" in row["note"]) == bool(options)
    missing = tmp_path / "out" / "tables" / "acq_missing.csv"
    assert missing.exists() == (gone is not None)
    if gone:
        assert "2 missing" in row["note"] and "1 runs without a replay directory" in row["note"]
        assert f"aligned10/{AA}/seed01/t4 aligned10/{AA}/seed01/t7" in row["note"]
        assert [tuple(r.values()) for r in read(missing)] == [
            ("aligned10", AA, "1", t, "no replay directory") for t in ("4", "7")]


def test_a_missing_record_is_counted_and_a_raised_fit_is_not_expected(runs, tmp_path):
    # The fit of t = 5 raised in the dsp_map run `fixture.ABSENT_SAMPLE`: 9 * 2 - 1 = 17 are expected,
    # whether or not that run has a replay directory.
    write_record(tmp_path / "replays", "aligned3", AA, 0, 4)
    folder = write_record(tmp_path / "replays", "aligned3", AA, 1, 4)
    (folder / "t004.npz").unlink()  # a row without its npz is no record
    with (folder / "acq_replay.csv").open("a") as handle:
        handle.write("5,5,additive/amp")  # nor is a torn row
    np.savez(folder / "t005.npz", **arrays())
    row = check(checks_of(runs, tmp_path, ts=(4, 5)), "replays_found")
    assert (row["value"], row["expected"], row["passed"]) == ("1", "17", "0")
    assert "16 missing" in row["note"] and "7 runs without a replay directory" in row["note"]
    missing = read(tmp_path / "out" / "tables" / "acq_missing.csv")
    assert len(missing) == 16
    where = dict(family="aligned3", method=AA)
    assert pick(missing, "reason", seed=0, t=5, **where) == ["no record"]
    assert pick(missing, "t", seed=1, **where) == ["4", "5"]
    assert pick(missing, "t", family="aligned3", method=DSP, seed=0) == ["4"]
    write_record(tmp_path / "replays", "aligned3", DSP, 0, 4)
    row = check(checks_of(runs, tmp_path, ts=(4, 5)), "replays_found")
    assert (row["value"], row["expected"]) == ("2", "17")


def test_the_note_names_the_first_missing_replays_only():
    missing = [{"family": "f", "method": "m", "seed": 0, "t": t, "reason": "no record"} for t in range(12)]
    note = acq_tables.found_check(5, 17, missing, n_raised=3, subset=False)["note"]
    assert "12 missing" in note and "acq_missing.csv" in note
    assert "f/m/seed00/t9" in note and "f/m/seed00/t10" not in note


@pytest.mark.parametrize("error, passed", [(3e-8, "1"), (1.2e-7, "0")])
def test_gradient_identity(runs, tmp_path, error, passed):
    # Relative to the largest gradient, 6: 5e-9 and 2e-8 against the tolerance of 1e-8.
    write_record(tmp_path / "replays", "aligned3", AA, 0, 4)
    write_record(tmp_path / "replays", "aligned3", AA, 0, 7,
                 arrays(grad_stored=WEIGHTED.sum(axis=0) + [0, 0, 0, error, 0, 0]))
    row = check(checks_of(runs, tmp_path), "gradient_identity")
    assert row["passed"] == passed and float(row["value"]) == pytest.approx(error / 6)


@pytest.mark.parametrize("off_S, passed", [(0.0, "1"), (-1e-15, "0")])
def test_oracle_gradient_zero_off_S(runs, tmp_path, off_S, passed):
    on_S = np.isin(np.arange(6), fixture.S)
    write_record(tmp_path / "replays", "aligned3", AA, 0, 4)  # its gradient off S is not looked at
    write_record(tmp_path / "replays", "aligned3", ORACLE, 0, 4, arrays(
        grad_stored=np.where(on_S, WEIGHTED.sum(axis=0), off_S),
        grad_stored_by_draw=np.where(on_S, WEIGHTED / WEIGHT[:, None], 0.0)))
    row = check(checks_of(runs, tmp_path), "oracle_gradient_zero_off_S")
    assert (float(row["value"]), row["passed"]) == (abs(off_S), passed)


def test_without_an_oracle_replay_its_check_does_not_apply(tables):
    assert check(read(tables / "crosschecks_acq.csv"), "oracle_gradient_zero_off_S")["passed"] == ""


# --- the format, and what is loaded ---


def test_the_constants_are_those_of_the_replay_module():
    """Read as text, since importing the module loads torch."""
    source = (REPO / "experiments" / "acq_replay.py").read_text()
    assert f"REPLAY_T: tuple[int, ...] = {acq_tables.REPLAY_T}" in source
    assert "REPRODUCED_TOL = 1e-6" in source and acq_tables.TOL == 1e-6
    for name in (*acq_tables.ARRAYS, *acq_tables.KINDS, "device", "source_device", "logged_acq_value",
                 "acq_value_diff", "winner_kind", "wall_s"):
        assert f'"{name}"' in source or f"{name}=" in source, name


def test_acq_tables_loads_neither_torch_nor_pandas():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import acq_tables; "
            "assert not {'pandas', 'matplotlib', 'torch', 'jax'} & set(sys.modules)")
    subprocess.run([sys.executable, "-c", code, str(HERE)], check=True)
