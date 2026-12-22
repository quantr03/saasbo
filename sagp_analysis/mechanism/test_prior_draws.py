"""Tests of `prior_draws.py` against the priors the four cells declare.

`prior_draws` loads jax, numpyro and torch, so it is imported in a fixture, when a test first needs
it. There, too, the mark below reaches a deprecation warning that importing torch raises.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

import hyper  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:`torch.jit.script` is deprecated:FutureWarning")

CELL_KEYS = [(structure, prior) for structure in ("additive", "product")
             for prior in ("amplitude", "lengthscale")]


@pytest.fixture(scope="module")
def draw():
    from prior_draws import prior_draws

    return prior_draws


def test_prior_draws_match_declared_priors(draw):
    from sagp.gp import ACTIVE_EPS

    draws = draw(("additive", "amplitude"), D=100, n=4096, seed=0)
    assert np.log(draws["kernel_ell"]).std() == pytest.approx(1.5, abs=0.03)
    assert np.median(draws["_a_sq"]) == pytest.approx(1.0, abs=0.05)
    # The calibration target on record: quartiles 17, 37 and 64 to 65.
    assert np.median((draws["a_sq"] > ACTIVE_EPS).sum(axis=1)) == pytest.approx(37, abs=2)


@pytest.mark.parametrize("cell_key", CELL_KEYS)
def test_every_cell_gives_its_stored_sites_under_the_default_alpha(draw, cell_key):
    from sagp.gp import CELLS

    n, D = 4096, 5
    cell = CELLS[cell_key]
    draws = draw(cell_key, D=D, n=n, seed=1)
    assert set(draws) == set(cell.sites)  # what `fit` keeps, so the observed targets are not in it
    assert {a.dtype for a in draws.values()} == {np.dtype(np.float64)}
    local, native = {"amplitude": ("_a_sq", "a_sq"),
                     "lengthscale": ("_kernel_inv_length_sq", "kernel_inv_length_sq")}[cell_key[1]]
    assert draws[local].shape == draws[native].shape == (n, D)
    np.testing.assert_allclose(draws[native], draws["kernel_tausq"][:, None] * draws[local])
    # The median of a half-Cauchy(alpha) is alpha.
    assert np.median(draws["kernel_tausq"]) == pytest.approx(cell.alpha_default, rel=0.1)
    for site in set(draws) & set(hyper.PRIOR_LOG_SD):
        assert np.log(draws[site]).std() == pytest.approx(hyper.PRIOR_LOG_SD[site], rel=0.03)


def test_the_seed_fixes_the_draws(draw):
    first, again, other = (draw(("product", "amplitude"), D=3, n=8, seed=s) for s in (0, 0, 1))
    np.testing.assert_array_equal(first["kernel_ell"], again["kernel_ell"])
    assert (first["kernel_ell"] != other["kernel_ell"]).all()
