"""Tests of `hyper.py` on hand-set arrays, and on runs of `fixture.py` whose draws are overwritten.

The fixture's runs have T = 8 and no iteration of `common.T_GRID`, so tests of `contraction_rows` set
their own grid.
"""
from __future__ import annotations

import dataclasses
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

import common  # noqa: E402
import fixture  # noqa: E402
import hyper  # noqa: E402

AA, DSP, SOBOL = fixture.METHODS
PRIOR = {"kernel_ell": np.exp([-1.0, 0.0, 1.0])}  # log draws with median 0 and variance 1


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return fixture.build(tmp_path_factory.mktemp("shared") / "runs")


@pytest.fixture
def copy(root, tmp_path):
    """Load a private copy of a run of `aligned3`, seed 0, whose sample files a test may change."""
    def load_copy(method):
        return common.load_run(shutil.copytree(root / "aligned3" / method / "seed00", tmp_path / method))
    return load_copy


def write_draws(run, t, **sites):
    np.savez(run.dir / "samples" / f"t{t:03d}.npz", status="ok", nuts_attempts=1, schema_version=2,
             **sites)


def pick(rows, column, **where):
    """The values of `column`, in order, among the rows that match `where`."""
    return [r[column] for r in rows if all(r[k] == v for k, v in where.items())]


def test_importing_hyper_loads_no_model_code():
    code = ("import sys, hyper; "
            "print(sorted({'sagp', 'torch', 'jax', 'numpyro'} & set(sys.modules)))")
    done = subprocess.run([sys.executable, "-c", code], cwd=HERE, capture_output=True, text=True,
                          check=True)
    assert done.stdout.strip() == "[]"


# --- the statistics of one pool ---


def test_contraction_zero_on_prior_draws():
    rng = np.random.default_rng(0)
    log_draws, log_prior = rng.normal(0.0, hyper.PRIOR_LOG_SD["kernel_ell"], (2, 20_000))
    stats = hyper.pooled_stats(log_draws, log_prior)
    assert abs(stats["contraction"]) < 0.05
    assert stats["ks"] < 0.02
    assert abs(stats["shift"]) < 0.05


def test_contraction_one_on_constant():
    log_prior = np.random.default_rng(0).normal(0.0, 1.5, 20_000)
    stats = hyper.pooled_stats(np.full(1000, 8.0), log_prior)
    assert (stats["var_ratio"], stats["contraction"], stats["ks"]) == (0.0, 1.0, 1.0)
    assert stats["shift"] == 8.0 - np.median(log_prior)


def test_contraction_is_negative_on_draws_wider_than_the_prior():
    stats = hyper.pooled_stats(np.array([-2.0, 0.0, 2.0]), np.array([-1.0, 0.0, 1.0]))
    assert (stats["var_ratio"], stats["contraction"], stats["shift"]) == (4.0, -3.0, 0.0)


# --- contraction of a run ---


def test_pooling_window_truncates_at_ends(root, monkeypatch):
    # BO rows are t = 3..7: the grid points 2 and 8 lie outside, and 3 and 7 lose two fits each.
    monkeypatch.setattr(common, "T_GRID", (2, 3, 5, 7, 8))
    run = common.load_run(root / "aligned3" / AA / "seed00")
    rows = hyper.contraction_rows(run, common.coordinate_groups(run, None), PRIOR)
    assert pick(rows, "t", group="inactive") == [3, 5, 7]
    assert pick(rows, "n_fits", group="inactive") == [3, 5, 3]
    assert pick(rows, "n_values", group="inactive") == [3 * 16 * 4, 5 * 16 * 4, 3 * 16 * 4]
    assert pick(rows, "n_values", group="active") == [3 * 16 * 2, 5 * 16 * 2, 3 * 16 * 2]
    assert {(r["family"], r["method"], r["seed"], r["site"]) for r in rows} == {
        ("aligned3", AA, 0, "kernel_ell")}


def test_contraction_on_a_grid_of_the_caller(root):
    run = common.load_run(root / "aligned3" / AA / "seed00")
    rows = hyper.contraction_rows(run, {"all": np.ones(6, dtype=bool)}, PRIOR, ts=(2, 4))
    assert [(r["t"], r["n_fits"]) for r in rows] == [(4, 4)]


def test_contraction_of_the_fits_that_passed(copy):
    # log ell is t in every draw. The fits at t = 4 and 5 passed, and the window of 7 is 5, 6 and 7.
    run = copy(AA)
    for t in range(3, 8):
        write_draws(run, t, kernel_ell=np.full((16, 6), math.exp(t)))
    statuses = ["excluded", "ok", "ok", "excluded", "excluded"]
    run = dataclasses.replace(run, rows=[{**r, "status": s} for r, s in zip(run.rows, statuses)])
    everything = {"all": np.ones(6, dtype=bool)}
    rows = hyper.contraction_rows(run, everything, PRIOR, ts=(3, 7), only_ok=True)
    assert [(r["t"], r["n_fits"], r["share_fits_ok"]) for r in rows] == [(3, 2, 1.0), (7, 1, 1.0)]
    assert [r["shift"] for r in rows] == pytest.approx([4.5, 5.0])
    unrestricted = hyper.contraction_rows(run, everything, PRIOR, ts=(3, 7))
    assert [(r["n_fits"], r["share_fits_ok"]) for r in unrestricted] == [(3, 2 / 3), (3, 1 / 3)]

    failed = dataclasses.replace(run, rows=[{**r, "status": "excluded"} for r in run.rows])
    assert hyper.contraction_rows(failed, everything, PRIOR, ts=(3, 7), only_ok=True) == []


def test_contraction_pools_fits_draws_and_coordinates(copy, monkeypatch):
    # log ell is t on the active coordinates in all 16 draws, and +1 or -1 by turns on the others.
    monkeypatch.setattr(common, "T_GRID", (5,))
    run = copy(AA)
    turns = np.where(np.arange(16) % 2 == 0, 1.0, -1.0)
    for t in range(3, 8):
        log_ell = np.tile(turns[:, None], (1, 6))
        log_ell[:, [1, 4]] = t
        write_draws(run, t, kernel_ell=np.exp(log_ell))
    statuses = ["ok", "excluded", "ok", "ok", "excluded"]
    run = dataclasses.replace(run, rows=[{**r, "status": s} for r, s in zip(run.rows, statuses)])
    active, inactive = hyper.contraction_rows(run, common.coordinate_groups(run, None), PRIOR)

    assert (active["group"], active["n_values"], active["n_fits"]) == ("active", 160, 5)
    assert active["share_fits_ok"] == 3 / 5
    assert active["shift"] == pytest.approx(5.0)
    assert active["var_ratio"] == pytest.approx(2.0 * 160 / 159)  # the variance of 3..7, unbiased
    assert active["contraction"] == pytest.approx(1.0 - 2.0 * 160 / 159)
    assert active["ks"] == pytest.approx(1.0)
    assert active["within_sd"] == pytest.approx(0.0, abs=1e-12)  # each chain is stuck

    assert (inactive["group"], inactive["n_values"]) == ("inactive", 320)
    assert inactive["var_ratio"] == pytest.approx(320 / 319)
    assert inactive["within_sd"] == pytest.approx(math.sqrt(16 / 15))


def test_window_skips_an_iteration_without_draws(copy, monkeypatch):
    monkeypatch.setattr(common, "T_GRID", (3, 5))
    run = copy(AA)
    (run.dir / "samples" / "t005.npz").unlink()
    rows = hyper.contraction_rows(run, common.coordinate_groups(run, None), PRIOR)
    assert pick(rows, "n_fits", group="active") == [2, 4]


def test_contraction_with_a_group_that_changes_with_t(copy, monkeypatch):
    # The group is coordinate 0 at t = 3 and coordinates 0 and 1 at t = 4, and empty from then on.
    monkeypatch.setattr(common, "T_GRID", (4, 7))
    run = copy(AA)
    for t in range(3, 8):
        write_draws(run, t, kernel_ell=np.exp(np.tile(np.arange(6.0) + 10 * t, (16, 1))))
    mask = np.zeros((8, 6), dtype=bool)
    mask[3, 0] = mask[4, 0] = mask[4, 1] = True
    (row,) = hyper.contraction_rows(run, {"model_active": mask}, PRIOR)
    assert (row["t"], row["n_fits"], row["n_values"]) == (4, 2, 48)
    assert row["shift"] == pytest.approx(40.0)  # the median of 30, 40 and 41


def test_within_sd_of_single_draws_is_nan(copy, monkeypatch):
    monkeypatch.setattr(common, "T_GRID", (5,))
    run = copy(AA)
    for t in range(3, 8):
        write_draws(run, t, kernel_ell=np.full((1, 6), float(t)))
    (row,) = hyper.contraction_rows(run, {"all": np.ones(6, dtype=bool)}, PRIOR)
    assert math.isnan(row["within_sd"])
    assert row["shift"] == pytest.approx(math.log(5.0))


def test_contraction_needs_a_site_with_a_known_prior(root, monkeypatch):
    monkeypatch.setattr(common, "T_GRID", (5,))
    everything = {"all": np.ones(fixture.D, dtype=bool)}
    prior = {"kernel_ell": PRIOR["kernel_ell"], "_a_sq": np.array([0.5, 1.0, 2.0]),
             "a_sq": np.array([0.5, 1.0, 2.0])}
    sites = {}
    for method in fixture.METHODS:
        run = common.load_run(root / "aligned3" / method / "seed00")
        sites[method] = {r["site"] for r in hyper.contraction_rows(run, everything, prior)}
    assert sites == {AA: {"kernel_ell", "_a_sq"}, DSP: set(), SOBOL: set()}


# --- trajectories ---


def test_trajectory_groups_on_fixture(root):
    run = common.load_run(root / "aligned3" / AA / "seed00")
    rows = hyper.trajectory_rows(run, common.coordinate_groups(run, None))
    for group, n, middle in (("active", 32, 0.5), ("inactive", 64, 1.0)):
        assert pick(rows, "t", group=group, site="kernel_ell") == [3, 4, 5, 6, 7]
        assert pick(rows, "n_values", group=group, site="kernel_ell") == [n] * 5
        # `spread` is symmetric about 1 on the linear scale, so the median of the log is the mean of
        # the logs of its two middle values, 29/30 and 31/30, times the group's level.
        expected = math.log10(middle) + (math.log10(29 / 30) + math.log10(31 / 30)) / 2
        assert pick(rows, "median", group=group, site="kernel_ell") == pytest.approx([expected] * 5)
    assert {r["site"] for r in rows if r["group"]} == {"a_sq", "_a_sq", "kernel_ell"}
    assert {r["site"] for r in rows if not r["group"]} == {"kernel_tausq", "noise"}
    assert pick(rows, "median", site="noise") == pytest.approx([-4.0] * 5)
    assert pick(rows, "n_values", site="noise") == [16] * 5
    assert {r["status"] for r in rows} == {"excluded"}


def test_trajectory_quartiles_on_hand_set_draws(copy):
    # One coordinate, five draws of 10^0 .. 10^4.
    run = copy(AA)
    draws = np.ones((5, 6))
    draws[:, 0] = 10.0 ** np.arange(5)
    write_draws(run, 3, a_sq=draws, kernel_tausq=10.0 ** -np.arange(5))
    first = np.arange(6) == 0
    rows = [r for r in hyper.trajectory_rows(run, {"first": first}) if r["t"] == 3]
    assert [(r["group"], r["site"]) for r in rows] == [("first", "a_sq"), ("", "kernel_tausq")]
    assert [rows[0][q] for q in ("q25", "median", "q75")] == pytest.approx([1.0, 2.0, 3.0])
    assert [rows[1][q] for q in ("q25", "median", "q75")] == pytest.approx([-3.0, -2.0, -1.0])


def test_trajectory_without_a_sample_file(root):
    dsp = common.load_run(root / "aligned3" / DSP / "seed00")
    rows = hyper.trajectory_rows(dsp, common.coordinate_groups(dsp, None))
    assert pick(rows, "t", group="active", site="lengthscale") == [3, 4, 6, 7]
    assert pick(rows, "median", group="active", site="lengthscale") == pytest.approx(
        [math.log10(0.5)] * 4)
    assert {r["status"] for r in rows} == {"ok"}
    sobol = common.load_run(root / "aligned3" / SOBOL / "seed00")
    assert hyper.trajectory_rows(sobol, common.coordinate_groups(sobol, None)) == []


def test_trajectory_of_draws_on_the_active_columns_only(copy):
    # `oracle_S` stores one column per coordinate of S = (1, 4).
    run = copy(DSP)
    for t in (3, 4, 6, 7):
        write_draws(run, t, lengthscale=np.array([[1.0, 100.0]]), noise=np.array([1e-4]))
    rows = hyper.trajectory_rows(run, common.coordinate_groups(run, None))
    assert {r["group"] for r in rows} == {"active", ""}
    assert pick(rows, "median", group="active") == pytest.approx([1.0] * 4)
    assert pick(rows, "n_values", group="active") == [2] * 4
    everything = {"all": np.ones(6, dtype=bool)}
    assert {r["group"] for r in hyper.trajectory_rows(run, everything)} == {""}

    write_draws(run, 3, lengthscale=np.ones((1, 3)))
    with pytest.raises(ValueError, match="3 columns"):
        hyper.trajectory_rows(run, common.coordinate_groups(run, None))


def test_trajectory_with_a_group_that_changes_with_t(root):
    run = common.load_run(root / "aligned3" / AA / "seed00")
    mask = np.zeros((8, 6), dtype=bool)
    mask[4, 0] = mask[6, :3] = True
    rows = hyper.trajectory_rows(run, {"model_active": mask})
    assert pick(rows, "t", group="model_active", site="a_sq") == [4, 6]
    assert pick(rows, "n_values", group="model_active", site="a_sq") == [16, 48]


# --- reduction over seeds ---


def row(seed, t, contraction, within_sd=1.0, **more):
    return {"family": "aligned3", "method": AA, "seed": seed, "t": t, "contraction": contraction,
            "within_sd": within_sd, **more}


def test_summarize_takes_seeds_as_units():
    rows = [row(0, 20, 0.1, math.nan), row(1, 20, 0.3), row(2, 20, 0.8, 3.0),
            row(0, 30, 0.5, math.nan)]
    table = hyper.summarize(rows, by=("family", "method", "t"), quantities=("contraction", "within_sd"))
    assert [(r["t"], r["quantity"], r["median"], r["n_seeds"]) for r in table] == [
        (20, "contraction", 0.3, 3), (20, "within_sd", 2.0, 2), (30, "contraction", 0.5, 1)]
    assert (table[0]["family"], table[0]["method"]) == ("aligned3", AA)
    median, low, high = common.seed_interval(np.array([0.1, 0.3, 0.8]))
    assert (table[0]["median"], table[0]["low"], table[0]["high"]) == (median, low, high)


def test_summarize_reduces_a_seed_to_one_value():
    # Without t in `by`, seed 0 counts once, with the mean of its two iterations.
    rows = [row(0, 20, 0.0), row(0, 30, 0.5), row(1, 20, 0.75)]
    (cell,) = hyper.summarize(rows, by=("family", "method"), quantities=("contraction",))
    assert (cell["median"], cell["n_seeds"]) == (0.5, 2)


def test_summarize_serves_trajectory_rows(root):
    rows = []
    for seed in fixture.SEEDS:
        run = common.load_run(root / "aligned3" / AA / f"seed{seed:02d}")
        rows += hyper.trajectory_rows(run, common.coordinate_groups(run, None))
    table = hyper.summarize(rows, by=("family", "method", "group", "site", "t"), quantities=("median",))
    (cell,) = [r for r in table if (r["group"], r["site"], r["t"]) == ("", "noise", 7)]
    assert (cell["quantity"], cell["n_seeds"]) == ("median", 2)
    assert cell["median"] == pytest.approx(-4.0)


@pytest.mark.parametrize("by", [("family", "group"), ("method", "group")])
def test_summarize_refuses_to_mix_families_or_methods(by):
    with pytest.raises(ValueError, match="family and method"):
        hyper.summarize([row(0, 20, 0.1, group="active")], by=by, quantities=("contraction",))
