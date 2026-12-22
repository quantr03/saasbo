"""Tests of `infogain.py`: closed forms, the model the runs predicted with, and the fixture's runs.

`infogain` loads jax, numpyro and torch, so it is imported in a fixture, when a test first needs it.
There, too, the mark below reaches a deprecation warning that importing torch raises.
"""
from __future__ import annotations

import dataclasses
import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

import common  # noqa: E402
import fixture  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:`torch.jit.script` is deprecated:FutureWarning")

AA, DSP, SOBOL = fixture.METHODS
BO_TS = range(fixture.N_INIT, fixture.T)


@pytest.fixture(scope="module")
def infogain():
    import infogain

    return infogain


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return fixture.build(tmp_path_factory.mktemp("infogain") / "runs")


def matern52(X, ell):
    """The ARD Matern-5/2 matrix of the rows of X, written out independently of `sagp`."""
    s = np.sqrt(5.0 * (((X[:, None] - X[None]) / ell) ** 2).sum(axis=-1))
    return (1.0 + s + s**2 / 3.0) * np.exp(-s)


def cell_draws(method, D, rng):
    """Two hand-made draws of a cell, with every site `FittedGP.from_draws` reads."""
    draws = {"mean": rng.normal(size=2), "noise": np.array([0.05, 0.2])}
    tausq = np.array([0.3, 0.6])
    local, ell = rng.uniform(0.2, 2.0, (2, D)), rng.uniform(0.3, 1.5, (2, D))
    if method.endswith("amplitude"):
        return {**draws, "kernel_tausq": tausq, "_a_sq": local, "a_sq": tausq[:, None] * local,
                "kernel_ell": ell}
    return {**draws, "outputscale": np.array([0.7, 1.8]), "kernel_tausq": tausq,
            "_kernel_inv_length_sq": ell**-2.0 / tausq[:, None],
            "kernel_inv_length_sq": ell**-2.0, "lengthscale": ell}


# --- info_gain ---


def test_ig_diagonal_kernel_reaches_ceiling(infogain):
    ig, ceiling = infogain.info_gain(2.0 * np.eye(5), 0.5)
    assert ig == pytest.approx(2.5 * math.log(5.0), rel=1e-12)
    assert ceiling == pytest.approx(2.5 * math.log(5.0), rel=1e-12)
    assert type(ig) is type(ceiling) is float


def test_ig_rank_one(infogain):
    ig, ceiling = infogain.info_gain(2.0 * np.ones((5, 5)), 0.5)
    assert ig == pytest.approx(0.5 * math.log(21.0), rel=1e-12)
    assert ceiling == pytest.approx(2.5 * math.log(5.0), rel=1e-12)


def test_ratio_at_most_one_on_random_psd(infogain):
    rng = np.random.default_rng(0)
    for rank in (1, 3, 8, 20):
        for noise in (1e-4, 0.1, 10.0):
            root = rng.normal(size=(8, rank))
            ig, ceiling = infogain.info_gain(root @ root.T, noise)
            assert 0.0 < ig < ceiling


# --- kernel_matrix ---


@pytest.mark.parametrize("method", common.CELL_DIRS)
def test_kernel_matrix_matches_model(infogain, method):
    from sagp.gp import FittedGP

    n, D = 6, 5
    rng = np.random.default_rng(1)
    X, X_test, y = rng.random((n, D)), rng.random((3, D)), rng.normal(size=n)
    y = (y - y.mean()) / y.std()
    draws = cell_draws(method, D, rng)
    fitted = FittedGP.from_draws(tuple(method.split("-")), X, y, draws)
    latent = np.asarray(fitted.posterior(X_test, observation_noise=False)[1])  # (draws, 3)

    stacked = np.vstack([X, X_test])
    for s in range(2):
        K = infogain.kernel_matrix(method, stacked, draws, s, None)
        assert K.shape == (n + 3, n + 3) and K.dtype == np.float64
        train = K[:n, :n] + float(fitted.noises()[s]) * np.eye(n)
        cross = K[:n, n:]
        expected = np.diag(K)[n:] - (cross * np.linalg.solve(train, cross)).sum(axis=0)
        np.testing.assert_allclose(expected, latent[s], rtol=0, atol=1e-8)


def test_typical_covariance_ratio(infogain):
    """Section 4.9: s equal amplitudes at lengthscale 0.5 give s^(-1/2) sqrt(0.60)."""
    X = np.random.default_rng(0).random((2000, 5))
    draws = {"a_sq": np.full((1, 5), 0.2), "kernel_ell": np.full((1, 5), 0.5)}
    K = infogain.kernel_matrix(AA, X, draws, 0, None)
    assert infogain.offdiag_sd_over_mean_diag(K) == pytest.approx(math.sqrt(0.60 / 5), abs=0.01)


def test_the_references_use_the_ard_matern_and_the_oracle_only_its_columns(infogain):
    X = np.random.default_rng(2).random((7, 6))
    ell = np.array([[0.4, 1.3]])
    draws = {"outputscale": np.array([1.7]), "kernel_inv_length_sq": ell**-2.0}
    active = np.array([4, 1])  # the order of S, which is not sorted in the stored runs
    np.testing.assert_allclose(infogain.kernel_matrix("oracle_S", X, draws, 0, active),
                               1.7 * matern52(X[:, [4, 1]], ell[0]), rtol=1e-12)
    np.testing.assert_allclose(infogain.kernel_matrix("dsp_map", X[:, :2], draws, 0, None),
                               1.7 * matern52(X[:, :2], ell[0]), rtol=1e-12)
    for wrong in (None, np.array([0, 1, 2])):
        with pytest.raises(ValueError, match="2 coordinates"):
            infogain.kernel_matrix("oracle_S", X, draws, 0, wrong)


def test_offdiag_sd_leaves_the_diagonal_out(infogain):
    K = np.array([[4.0, 1.0, 2.0], [1.0, 5.0, 3.0], [2.0, 3.0, 6.0]])
    assert infogain.offdiag_sd_over_mean_diag(K) == pytest.approx(math.sqrt(2.0 / 3.0) / 5.0)


# --- infogain_rows and fit_rows ---


def test_rows_of_a_cell_have_one_row_per_fit_and_draw(infogain, root):
    run = common.load_run(root / "aligned3" / AA / "seed01")
    rows = infogain.infogain_rows(run, ts=(2, 3, 7, 8))  # 2 is in the design, 8 beyond the run
    assert [(row["t"], row["draw"]) for row in rows] == [(t, s) for t in (3, 7) for s in range(16)]
    assert list(rows[0]) == ["family", "method", "seed", "t", "draw", "n", "ig", "ceiling", "ratio",
                             "offdiag_sd_over_mean_diag", "noise", "status"]
    row = rows[16 + 5]
    K = infogain.kernel_matrix(AA, run.X[:7], common.load_draws(run, 7), 5, None)
    ig, ceiling = infogain.info_gain(K, 1e-4)
    assert row == {"family": "aligned3", "method": AA, "seed": 1, "t": 7, "draw": 5, "n": 7,
                   "ig": ig, "ceiling": ceiling, "ratio": ig / ceiling,
                   "offdiag_sd_over_mean_diag": infogain.offdiag_sd_over_mean_diag(K),
                   "noise": 1e-4, "status": "excluded"}


def test_rows_skip_a_fit_without_samples_and_sobol(infogain, root):
    family, method, seed, absent = fixture.ABSENT_SAMPLE
    rows = infogain.infogain_rows(common.load_run(root / family / method / f"seed{seed:02d}"), BO_TS)
    assert [row["t"] for row in rows] == [t for t in BO_TS if t != absent]
    assert {row["status"] for row in rows} == {"ok"}
    assert infogain.infogain_rows(common.load_run(root / family / SOBOL / "seed00"), BO_TS) == []


def test_rows_of_the_oracle_take_the_columns_of_S_and_the_noise_floor(infogain, root, tmp_path):
    run = dataclasses.replace(common.load_run(root / "aligned3" / DSP / "seed00"),
                              dir=tmp_path, method="oracle_S", S=(4, 1))
    ell = np.array([[0.4, 1.3]])
    (tmp_path / "samples").mkdir()
    np.savez(tmp_path / "samples" / "t006.npz", outputscale=np.array([1.7]), mean=np.zeros(1),
             noise=np.array([1e-7]), kernel_inv_length_sq=ell**-2.0, lengthscale=ell, status="ok")
    (row,) = infogain.infogain_rows(run, BO_TS)
    ig, ceiling = infogain.info_gain(1.7 * matern52(run.X[:6][:, [4, 1]], ell[0]), 1e-4)
    assert (row["n"], row["noise"]) == (6, 1e-4)
    assert row["ig"] == pytest.approx(ig, rel=1e-9)
    assert row["ceiling"] == pytest.approx(ceiling, rel=1e-12)


def test_fit_rows_take_the_median_over_the_draws_of_each_fit(infogain):
    def draw(t, s, ratio, status):
        return {"family": "aligned3", "method": AA, "seed": 0, "t": t, "draw": s, "n": t,
                "ig": 10 * ratio, "ceiling": 10.0 + s, "ratio": ratio,
                "offdiag_sd_over_mean_diag": 2 * ratio, "noise": 0.1 * (s + 1), "status": status}

    rows = [draw(20, s, r, "excluded") for s, r in enumerate((0.9, 0.1, 0.2))]
    rows += [draw(30, 0, 0.5, "ok")]
    first, second = infogain.fit_rows(rows)
    assert first == {"family": "aligned3", "method": AA, "seed": 0, "t": 20, "n": 20,
                     "ig": 2.0, "ceiling": 11.0, "ratio": 0.2, "offdiag_sd_over_mean_diag": 0.4,
                     "noise": pytest.approx(0.2), "n_draws": 3, "share_fits_ok": 0.0}
    assert (second["t"], second["n_draws"], second["share_fits_ok"]) == (30, 1, 1.0)
