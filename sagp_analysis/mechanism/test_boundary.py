"""Tests of `boundary.py` on the runs tree of `fixture.py`.

Expected numbers are the facts of the fixture's docstring, or are counted by hand from the design
matrix printed there, in which case a comment says so.
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(HERE)]

import boundary  # noqa: E402
import common  # noqa: E402
import fixture  # noqa: E402

AA, DSP, SOBOL = fixture.METHODS
ALL = {"all": np.ones(fixture.D, dtype=bool)}


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return fixture.build(tmp_path_factory.mktemp("shared") / "runs")


def load(root, method, seed=0):
    return common.load_run(root / "aligned3" / method / f"seed{seed:02d}")


def pick(rows, column, **where):
    """The values of `column`, in order, among the rows that match `where`."""
    return [r[column] for r in rows if all(r[k] == v for k, v in where.items())]


# --- boundary share ---


def test_at_bound():
    x = np.array([0.0, 0.004, 0.005, 0.006, 0.5, 0.994, 0.996, 1.0])
    assert boundary.at_bound(x, 0.0).tolist() == [True] + [False] * 6 + [True]
    assert boundary.at_bound(x, 0.005).tolist() == [True] * 3 + [False] * 3 + [True] * 2


@pytest.mark.parametrize("seed", fixture.SEEDS)
def test_boundary_share_exact(root, seed):
    run = load(root, AA, seed)
    rows = boundary.boundary_rows(run, common.coordinate_groups(run, None))
    assert pick(rows, "t", group="inactive", band=0.0) == [3, 4, 5, 6, 7]
    assert pick(rows, "n_coords", group="inactive", band=0.0) == [4] * 5
    share = pick(rows, "share", group="inactive", band=0.0)
    assert share == [1 / 4, 1.0, 1.0, 2 / 4, 2 / 4]
    assert np.mean(share) == 13 / 20
    assert (rows[0]["family"], rows[0]["method"], rows[0]["seed"]) == ("aligned3", AA, seed)


def test_band_is_monotone(root):
    rows = boundary.boundary_rows(load(root, AA), ALL)
    by_band = np.array([pick(rows, "share", band=band) for band in boundary.BANDS])
    assert (np.diff(by_band, axis=0) >= 0).all()
    # By hand: x_1 of t = 7 is 0.00390625 from 1.0, so it joins x_0 and x_2 at the second band.
    assert by_band[:, 4].tolist() == [2 / 6, 3 / 6, 3 / 6]


@pytest.mark.parametrize("seed", fixture.SEEDS)
def test_share_correct_end(root, seed):
    run, x_star = load(root, AA, seed), fixture.x_star(seed)
    rows = boundary.boundary_rows(run, common.coordinate_groups(run, x_star), x_star=x_star)
    exact = {"group": "active_opt_bound", "band": 0.0}
    assert pick(rows, "share", **exact) == [0, 1, 1, 1, 0]
    assert pick(rows, "share_correct_end", **exact) == [0, 1, 0, 1, 0]
    # By hand: the band of 0.005 takes in x_1 of t = 7, on the side of the optimum.
    assert pick(rows, "share_correct_end", group="active_opt_bound", band=0.005) == [0, 1, 0, 1, 1]
    # The other groups hold a coordinate whose optimum is interior.
    assert {r["group"] for r in rows if "share_correct_end" in r} == {"active_opt_bound"}
    assert {r["group"] for r in rows} == {
        "active", "inactive", "active_opt_bound", "active_opt_interior"}


def test_sobol_run_has_zero_exact_share(root):
    for seed in fixture.SEEDS:
        run = load(root, SOBOL, seed)
        rows = boundary.boundary_rows(run, common.coordinate_groups(run, None))
        assert pick(rows, "share", band=0.0) == [0.0] * 10  # 5 rows, 2 groups


def test_a_group_may_change_with_t_and_be_empty(root):
    mask = np.zeros((fixture.T, fixture.D), dtype=bool)
    mask[4, [0, 4]] = True  # by hand: x_0 = 1.0 and x_4 = 0.5 at t = 4
    mask[5, 1] = True  # by hand: x_1 = 0.0 at t = 5
    groups = {"model_active": mask}
    rows = boundary.boundary_rows(load(root, AA), groups)
    assert pick(rows, "t", band=0.0) == [4, 5]
    assert pick(rows, "share", band=0.0) == [0.5, 1.0]
    assert pick(rows, "n_coords", band=0.0) == [2, 1]
    # By hand: t = 4 copies x_0 and x_4 of its parent t = 3, and t = 5 moves x_1 away from t = 4's 1.0.
    assert pick(boundary.inheritance_rows(load(root, AA), groups), "share_equal") == [1.0, 0.0]


# --- inheritance ---


def shares(row):
    return [row[f"share_{kind}"] for kind in ("equal", "near", "new_bound", "other")]


@pytest.mark.parametrize("seed", fixture.SEEDS)
def test_inheritance_counts(root, seed):
    rows = boundary.inheritance_rows(load(root, AA, seed), ALL)
    assert [r["parent"] for r in rows] == [2, 3, 4, 4, 6]  # t = 6 and t = 7 are ties
    assert [r["share_equal"] for r in rows] == [4 / 6, 2 / 6, 4 / 6, 3 / 6, 3 / 6]
    assert shares(rows[0]) == [4 / 6, 0, 1 / 6, 1 / 6]
    # By hand, t = 5 against t = 4: x_1 goes from one end to the other, x_4 from 0.5 to 0.25.
    assert shares(rows[2]) == [4 / 6, 0, 1 / 6, 1 / 6]
    # By hand, t = 7 against t = 6: x_1 is near, x_4 leaves 1.0 and x_5 moves by 0.125.
    assert shares(rows[4]) == [3 / 6, 1 / 6, 0, 2 / 6]


@pytest.mark.parametrize("seed", fixture.SEEDS)
def test_an_equal_coordinate_is_told_apart_by_whether_it_is_at_a_bound(root, seed):
    # By hand, the coordinates equal to the parent's: 1, 2, 3, 5 in the interior at t = 3; 0 at 1.0 and 4 at
    # 0.5 at t = 4; 0, 2, 3, 5 at a bound at t = 5; 0, 1, 2 at a bound at t = 6; 0 and 2 at a bound and 3 at
    # 0.25 at t = 7. Seed 1 swaps the ends.
    rows = boundary.inheritance_rows(load(root, AA, seed), ALL)
    assert [r["share_equal_interior"] for r in rows] == [4 / 6, 1 / 6, 0, 0, 1 / 6]
    assert [r["share_equal_bound"] for r in rows] == [0, 1 / 6, 4 / 6, 3 / 6, 2 / 6]
    for row in rows:
        assert row["share_equal"] == pytest.approx(row["share_equal_interior"] + row["share_equal_bound"])


def test_points_pushed_to_the_bounds_independently_are_equal_only_there(root):
    run, rng = load(root, AA), np.random.default_rng(0)
    X = rng.random((40, fixture.D))
    pushed = rng.random(X.shape) < 0.8
    X[pushed] = rng.integers(0, 2, pushed.sum())
    rows = boundary.inheritance_rows(dataclasses.replace(run, X=X), ALL)
    assert {r["share_equal_interior"] for r in rows} == {0.0}
    assert np.mean([r["share_equal_bound"] for r in rows]) > 0.4  # though nothing was inherited


def test_inheritance_splits_by_group_with_one_parent(root):
    run = load(root, AA)
    rows = boundary.inheritance_rows(run, common.coordinate_groups(run, None))
    # By hand at t = 3: x_1 is copied and x_4 moves; x_2, x_3 and x_5 are copied and x_0 goes to 1.0.
    at_3 = {r["group"]: r for r in rows if r["t"] == 3}
    assert at_3["active"]["parent"] == at_3["inactive"]["parent"] == 2
    assert shares(at_3["active"]) == [1 / 2, 0, 0, 1 / 2]
    assert shares(at_3["inactive"]) == [3 / 4, 0, 1 / 4, 0]
    for row in rows:
        assert sum(shares(row)) == pytest.approx(1.0)


def test_new_bound_takes_precedence_over_near(root):
    run = load(root, AA)
    X = run.X.copy()
    X[3] = X[2]
    X[2, 0], X[3, 0] = 0.998, 1.0
    rows = boundary.inheritance_rows(dataclasses.replace(run, X=X), ALL)
    assert shares(rows[0]) == [5 / 6, 0, 1 / 6, 0]


# --- faces ---


def test_faces(root):
    run = load(root, AA)
    X = run.X.copy()
    X[3:, fixture.S] = [[0.5, 0.5], [0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 0.5]]
    X[0, fixture.S] = 1.0  # the initial design does not count
    run = dataclasses.replace(run, X=X)
    rows = boundary.face_rows(run, common.coordinate_groups(run, None))
    assert [r["t"] for r in rows] == [3, 4, 5, 6, 7]
    assert [r["n_faces"] for r in rows] == [4] * 5
    assert [r["faces_visited"] for r in rows] == [0, 2, 3, 3, 3]
    assert [r["vertices_visited"] for r in rows] == [0, 1, 2, 2, 2]
    assert [r["queries_at_a_vertex"] for r in rows] == [0, 1, 2, 3, 3]
    assert boundary.face_rows(run, ALL) == []
    # Without a coordinate there is no face, and not every query is at a vertex.
    assert boundary.face_rows(run, {"active": np.zeros(fixture.D, dtype=bool)}) == []


# --- summary over seeds ---


def test_summarize_averages_within_a_run_then_takes_the_median_over_seeds():
    # Per-run means 0.2, 0.4 and 0.9 from 1, 2 and 3 rows; pooling the rows would give another value.
    values = {0: [0.2], 1: [0.3, 0.5], 2: [0.8, 0.9, 1.0]}
    rows = [{"family": "f", "method": "m", "seed": seed, "t": 20 + i, "group": "all", "band": 0.0,
             "share": v} for seed, vs in values.items() for i, v in enumerate(vs)]
    rows.append({**rows[0], "t": 19, "share": 99.0})  # in no bin
    rows[-2]["share_correct_end"] = 0.25  # defined on one seed only
    share, correct = boundary.summarize(rows)
    median, low, high = common.seed_interval(np.array([0.2, 0.4, 0.9]))
    assert share == {
        "family": "f", "method": "m", "group": "all", "band": 0.0, "t_bin": "20-39",
        "quantity": "share", "median": pytest.approx(median), "low": pytest.approx(low),
        "high": pytest.approx(high), "n_seeds": 3}
    assert median == 0.4
    assert (correct["quantity"], correct["median"], correct["n_seeds"]) == ("share_correct_end", 0.25, 1)


def test_summarize_on_the_fixture(root):
    runs = list(common.iter_runs(root, fixture.FAMILIES, (AA,), fixture.SEEDS))
    rows = [row for run in runs
            for row in boundary.boundary_rows(run, common.coordinate_groups(run, None))]
    table = boundary.summarize(rows, bins=((3, 4), (6, 7)))
    cells = pick(table, "median", family="aligned10", group="inactive", band=0.0)
    assert cells == [(1 / 4 + 1) / 2, 1 / 2]  # by hand from the shares above; t = 5 is in no bin
    assert pick(table, "t_bin", family="aligned10", group="inactive", band=0.0) == ["3-4", "6-7"]
    assert len(table) == 2 * 2 * 3 * 2 and {r["n_seeds"] for r in table} == {2}
    assert boundary.summarize(rows) == []  # t = 3..7 lie below the default bins


def test_summarize_other_rows_and_keys(root):
    runs = [load(root, AA, seed) for seed in fixture.SEEDS]
    faces = [r for run in runs for r in boundary.face_rows(run, common.coordinate_groups(run, None))]
    table = boundary.summarize(faces, by=("family", "method", "t"))
    # By hand: x_1 is at 1, 0, 1 at t = 4, 5, 6 and x_4 at 1 at t = 6.
    assert pick(table, "median", quantity="faces_visited") == [0, 1, 2, 3, 3]
    assert pick(table, "median", quantity="vertices_visited") == [0, 0, 0, 1, 1]
    inherited = [r for run in runs for r in boundary.inheritance_rows(run, ALL)]
    table = boundary.summarize(inherited, by=("family", "method", "group", "t_bin"),
                               bins=((3, 3),))
    assert [(r["quantity"], r["median"]) for r in table] == [
        ("share_equal", 4 / 6), ("share_equal_interior", 4 / 6), ("share_equal_bound", 0),
        ("share_near", 0), ("share_new_bound", 1 / 6), ("share_other", 1 / 6)]


@pytest.mark.parametrize("by", [("family", "group"), ("method", "group")])
def test_summarize_refuses_to_mix_families_or_methods(root, by):
    with pytest.raises(ValueError, match="family and method"):
        boundary.summarize(boundary.boundary_rows(load(root, AA), ALL), by=by)
