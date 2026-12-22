"""Tests of `otsd.py`: tours worked out by hand, and the row format on the runs tree of `fixture.py`."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(HERE)]

import common  # noqa: E402
import fixture  # noqa: E402
from otsd import nn_step, otsd_path, otsd_rows, psi, summarize  # noqa: E402

AA, DSP, SOBOL = fixture.METHODS


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """`aligned3`, `additive-amplitude`, seed 0."""
    root = fixture.build(tmp_path_factory.mktemp("otsd") / "runs")
    return common.load_run(root / "aligned3" / AA / "seed00")


def pick(rows, column, **where):
    """The values of `column`, in order, among the rows that match `where`."""
    return [r[column] for r in rows if all(r[k] == v for k, v in where.items())]


# --- the tour ---


def test_otsd_collinear():      # 0, 1, 0.5 on one axis of R^3: closing the 2-tour costs 2, the midpoint inserts for free
    X = np.array([[0, 0, 0], [1, 0, 0], [0.5, 0, 0]], float)
    assert np.allclose(otsd_path(X), [0.0, 2.0, 2.0])


def test_otsd_square():         # corners in order: 0, 2, 2 + sqrt 2, 4
    X = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    assert np.allclose(otsd_path(X), [0.0, 2.0, 2.0 + 2 ** 0.5, 4.0])


def test_every_edge_of_the_tour_is_an_insertion_position():
    # The midpoint of each side of the square inserts for free, whichever side it is; the last one
    # listed lies on the edge that closes the tour.
    corners = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    midpoints = [[0.5, 0, 0], [1, 0.5, 0], [0.5, 1, 0], [0, 0.5, 0]]
    assert np.allclose(otsd_path(np.array(corners + midpoints, float))[3:], 4.0)


def test_duplicate_point_adds_nothing():
    X = np.random.default_rng(1).random((6, 4))
    path = otsd_path(np.vstack([X, X[2], X[0]]))
    assert np.allclose(path[:6], otsd_path(X))
    assert np.allclose(path[6:], path[5])


def test_single_point():
    assert otsd_path(np.zeros((1, 3))).tolist() == [0.0]


# --- the normalization ---


def test_psi_value():
    assert np.isclose(psi(3, np.array([2.0]))[0], 2 * 15 ** 0.5 * 3 ** (2 / 3))


def test_psi_refuses_d_below_3():
    for d in (1, 2):
        with pytest.raises(ValueError):
            psi(d, np.array([2.0]))


def test_uniform_points_stay_below_bound():     # 200 uniform points, d = 100, seed 0: otsd / psi < 1 at every t >= 2
    path = otsd_path(np.random.default_rng(0).random((200, 100)))
    ratio = path[1:] / psi(100, np.arange(2, 201))
    assert (ratio > 0).all() and (ratio < 1).all()


# --- the nearest earlier point ---


def test_nn_step():
    # The third point is nearest to the first (distance 1), the fourth repeats the second.
    X = np.array([[0, 0, 0, 0], [2, 2, 2, 2], [0, 1, 0, 0], [2, 2, 2, 2]], float)
    step = nn_step(X)
    assert np.isnan(step[0])
    assert np.allclose(step[1:], [2.0, 0.5, 0.0])


# --- rows ---


def test_projection_is_column_subset(run):
    rows = otsd_rows(run, common.coordinate_groups(run, None))
    for space, columns in {"full": range(6), "active": fixture.S, "inactive": (0, 2, 3, 5)}.items():
        X = run.X[:, list(columns)]
        assert pick(rows, "t", space=space) == list(range(fixture.T))
        assert set(pick(rows, "d", space=space)) == {len(columns)}
        assert np.allclose(pick(rows, "otsd", space=space), otsd_path(X))
        assert np.allclose(pick(rows, "nn_step", space=space), nn_step(X), equal_nan=True)


def test_rows_identity_and_normalization(run):
    rows = otsd_rows(run, common.coordinate_groups(run, None))
    assert list(rows[0]) == ["family", "method", "seed", "t", "space", "d", "otsd", "otsd_norm", "nn_step"]
    assert {(r["family"], r["method"], r["seed"]) for r in rows} == {("aligned3", AA, 0)}
    assert np.isnan(pick(rows, "otsd_norm", space="active")).all()  # d = 2
    norm = pick(rows, "otsd_norm", space="full")
    assert np.isnan(norm[0])
    # The value at index t is that of t + 1 points.
    assert np.allclose(norm[1:], otsd_path(run.X)[1:] / psi(6, np.arange(2, fixture.T + 1)))


def test_spaces_are_the_keys_of_groups(run):
    groups = {"some": np.arange(6) < 3, "none": np.zeros(6, dtype=bool)}
    assert {r["space"] for r in otsd_rows(run, groups)} == {"full", "some"}


# --- summary ---


def make_rows(method, otsd_by_seed, n_t=1, start=7):
    return [{"family": "aligned3", "method": method, "seed": seed, "t": t, "space": "full", "d": 6,
             "otsd": otsd, "otsd_norm": otsd / 10, "nn_step": 0.5}
            for seed, otsd in enumerate(otsd_by_seed) for t in range(start, start + n_t)]


def test_summarize_pairs_the_ratio_by_seed():
    # Ratios 1/2, 6/4, 8/8: median 1. Unpaired, the ratio of the medians would be 6/4.
    table = summarize(make_rows(AA, [1.0, 6.0, 8.0]), make_rows(SOBOL, [2.0, 4.0, 8.0]))
    assert [r["quantity"] for r in table] == ["otsd", "otsd_norm", "nn_step", "ratio_to_sobol"]
    assert all((r["family"], r["method"], r["space"], r["t"], r["n_seeds"])
               == ("aligned3", AA, "full", 7, 3) for r in table)
    for quantity, values in {"otsd": [1.0, 6.0, 8.0], "ratio_to_sobol": [0.5, 1.5, 1.0]}.items():
        [row] = [r for r in table if r["quantity"] == quantity]
        assert (row["median"], row["low"], row["high"]) == common.seed_interval(np.array(values))


def test_summarize_leaves_out_undefined_values():
    # Seed 0's sobol tour is 0 and seed 2 has no sobol run, so only seed 1 has a ratio.
    table = summarize(make_rows(AA, [1.0, 6.0, 8.0]), make_rows(SOBOL, [0.0, 4.0]))
    assert pick(table, "n_seeds", quantity="otsd") == [3]
    assert pick(table, "n_seeds", quantity="ratio_to_sobol") == [1]
    assert pick(table, "median", quantity="ratio_to_sobol") == [1.5]
    assert pick(summarize(make_rows(AA, [1.0]), []), "quantity") == ["otsd", "otsd_norm", "nn_step"]


def test_summarize_grid():
    rows = make_rows(AA, [1.0, 2.0], n_t=13, start=0)
    assert pick(summarize(rows, []), "t", quantity="otsd") == [0, 5, 10, 12]
    assert pick(summarize(rows, [], ts=(3, 4)), "t", quantity="otsd") == [3, 4]


def test_summarize_refuses_two_sobol_values_for_one_cell():
    with pytest.raises(ValueError, match="more than one"):
        summarize(make_rows(AA, [1.0]), make_rows(SOBOL, [2.0]) + make_rows(SOBOL, [3.0]))
