"""Tests of `kernel_dim.py`: the settings, the statistics and the gradient against independent numbers, and
the tables on hand-made parts.

`kernel_dim` loads jax, numpyro and torch, so it is imported in a fixture, when a test first needs it.
There, too, the mark below reaches a deprecation warning that importing torch raises.
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

import common  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:`torch.jit.script` is deprecated:FutureWarning")

AA, AL, PA, PL = CELL_KEYS = [tuple(name.split("-")) for name in common.CELL_DIRS]
SITES = {"amplitude": {"mean", "noise", "kernel_tausq", "_a_sq", "kernel_ell"},
         "lengthscale": {"outputscale", "mean", "noise", "kernel_tausq", "_kernel_inv_length_sq"}}
OFFDIAG, SHARE = "offdiag_sd_over_mean_diag", "share_offdiag_below_1e-8"


@pytest.fixture(scope="module")
def kernel_dim():
    import kernel_dim

    return kernel_dim


def matrix(kernel_dim, cell_key, X, ell0, n_active):
    """The kernel matrix of a setting on the rows of X, by the cell's own kernel."""
    import jax.numpy as jnp
    from sagp.gp import KERNELS

    params = {site: jnp.asarray(value)
              for site, value in kernel_dim.setting_params(cell_key, X.shape[1], ell0, n_active).items()}
    return np.asarray(KERNELS[cell_key][0](jnp.asarray(X), jnp.asarray(X), params))


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


# --- the data ---


def test_the_data_are_the_loops_own_design_and_standardized_noisy_values(kernel_dim):
    # The first 20 observations of a stored run at D = 100, which its fit at t = 20 saw.
    from sagp.bo import run_bo
    from synthobj.families import make_family

    state = run_bo(make_family("aligned3", 1, D=12), None, 1, T=20, n_init=20)
    X, z = kernel_dim.dataset(12, 20, 1)
    np.testing.assert_array_equal(X, state.X)
    np.testing.assert_allclose(z, (state.y - state.y.mean()) / state.y.std(), rtol=1e-12)
    assert not np.array_equal(kernel_dim.dataset(12, 20, 2)[1], z)


# --- the statistics of a matrix ---


def test_offdiag_of_identity(kernel_dim):
    stats = kernel_dim.offdiag_stats(3.0 * np.eye(5), 0.5)
    ceiling = 2.5 * math.log(7.0)
    assert stats == pytest.approx({
        OFFDIAG: 0.0, "offdiag_mean_over_mean_diag": 0.0, SHARE: 1.0, "ig": ceiling, "ceiling": ceiling,
        "ratio": 1.0, "diag_mean": 3.0}, rel=1e-12)


def test_offdiag_stats_of_a_known_matrix(kernel_dim):
    # Mean diagonal 2; of the three pairs one is 0.4, one -0.4 and one 1e-8, which is below 1e-8 of it.
    K = np.array([[1.0, 0.4, -0.4], [0.4, 2.0, 1e-8], [-0.4, 1e-8, 3.0]])
    stats = kernel_dim.offdiag_stats(K, 0.1)
    assert stats[OFFDIAG] == pytest.approx(math.sqrt(2 * 0.4**2 / 3) / 2, rel=1e-6)
    assert stats["offdiag_mean_over_mean_diag"] == pytest.approx(1e-8 / 6, rel=1e-6)
    assert stats[SHARE] == pytest.approx(1 / 3)  # the negative pair is not small
    assert stats["diag_mean"] == 2.0 and 0 < stats["ratio"] < 1


@pytest.mark.parametrize("K", [
    np.array([[1.0, 2.0], [2.0, 1.0]]) * 1e3,  # indefinite
    np.array([[np.inf, 1.0], [1.0, 1.0]]),
])
def test_a_matrix_without_a_factorization_has_no_information_gain(kernel_dim, K):
    stats = kernel_dim.offdiag_stats(K, 0.01)
    assert math.isnan(stats["ig"]) and math.isnan(stats["ratio"]) and math.isnan(stats["ceiling"])


# --- the settings ---


@pytest.mark.parametrize("cell_key", CELL_KEYS)
@pytest.mark.parametrize("n_active", [5, 40])
def test_settings_give_unit_diagonal(kernel_dim, cell_key, n_active):
    """The mean of the diagonal over [0,1]^D is 1. Product/amplitude, 1 + a^2 kbar per coordinate, has no
    scale of its own and a diagonal above 1: its mean is the product of 1 + a^2_j."""
    import jax.numpy as jnp
    from sagp.bo import initial_design
    from sagp.gp import cell_kernel_diag

    D, ell0 = 40, 0.5
    params = kernel_dim.setting_params(cell_key, D, ell0, n_active)
    diag = np.asarray(cell_kernel_diag(cell_key, jnp.asarray(initial_design(D, 4096, 0)),
                                       {site: jnp.asarray(value) for site, value in params.items()}))
    expected = np.prod(1.0 + params["a_sq"]) if cell_key == PA else 1.0
    assert diag.mean() == pytest.approx(expected, rel=2e-3)
    if cell_key == PL:
        np.testing.assert_allclose(diag, 1.0, rtol=1e-12)
    if cell_key == PA:
        assert 2.4 < expected < math.e


@pytest.mark.parametrize("cell_key", CELL_KEYS)
def test_the_native_parameters_of_the_settings(kernel_dim, cell_key):
    dense, sparse = (kernel_dim.setting_params(cell_key, 8, 0.2, k) for k in (8, 5))
    site = {"amplitude": "a_sq", "lengthscale": "kernel_inv_length_sq"}[cell_key[1]]
    assert len(set(dense[site])) == 1
    np.testing.assert_allclose(sparse[site] / sparse[site][0], [1.0] * 5 + [1e-4] * 3)
    for params in (dense, sparse):
        assert (params["mean"], params["noise"]) == (0.0, 0.01)
        if cell_key[1] == "amplitude":
            np.testing.assert_array_equal(params["kernel_ell"], 0.2)
        else:
            assert params[site][0] == pytest.approx(25.0)  # 1 / 0.2^2
        np.testing.assert_allclose(params["kernel_tausq"] * params["_" + site], params[site])


@pytest.mark.parametrize("cell_key", CELL_KEYS)
def test_sparse_matches_dense_on_active_subspace(kernel_dim, cell_key):
    """At D = 10 for all four cells. Not at large D: at D = 1000 the 995 other coordinates together carry
    2 % of the additive kernels' variance and of the product/lengthscale kernel's squared distance."""
    X = kernel_dim.dataset(10, 100, 0)[0]
    sparse = matrix(kernel_dim, cell_key, X, 0.5, 5)
    dense = matrix(kernel_dim, cell_key, X[:, :5], 0.5, 5)
    np.testing.assert_allclose(sparse, dense, rtol=0, atol=1e-3 * np.diag(dense).mean())
    assert np.abs(dense[~np.eye(100, dtype=bool)]).max() > 0.1  # so the tolerance is a small one


def test_dense_product_lengthscale_collapses_with_D(kernel_dim):
    """The matrix is far from diagonal at D = 10 and diagonal at D = 1000. At ell0 = 0.1 the collapse is
    well under way at D = 10: a typical pair is 13 lengthscales apart, where the kernel is about 1e-10."""
    def share(D, ell0):
        X = kernel_dim.dataset(D, 100, 0)[0]
        return kernel_dim.offdiag_stats(matrix(kernel_dim, PL, X, ell0, D), 0.01)[SHARE]
    assert share(10, 0.5) == 0.0 and share(1000, 0.5) > 0.99
    assert 0.7 < share(10, 0.1) < 0.9 and share(1000, 0.1) > 0.99


@pytest.mark.parametrize("D", [10, 1000])
def test_additive_amplitude_ratio_independent_of_D(kernel_dim, D):
    X = kernel_dim.dataset(D, 100, 0)[0]
    stats = kernel_dim.offdiag_stats(matrix(kernel_dim, AA, X, 0.5, 5), 0.01)
    assert stats[OFFDIAG] == pytest.approx(0.346, abs=0.03)


# --- the gradient ---


@pytest.mark.parametrize("cell_key", CELL_KEYS)
def test_potential_grad_matches_finite_differences(kernel_dim, cell_key):
    """Against central differences of the function NumPyro hands to NUTS for the cell's model."""
    import jax
    import jax.numpy as jnp
    import torch
    from numpyro.infer.util import initialize_model
    from sagp.gp import CELLS, CellGP

    D, rng = 4, np.random.default_rng(3)
    X, z = kernel_dim.dataset(D, 8, 0)
    params = {**kernel_dim.setting_params(cell_key, D, 0.5, D), "mean": 0.3, "noise": 0.05}
    for site in ("_a_sq", "_kernel_inv_length_sq", "kernel_ell"):
        if site in params:
            params[site] = params[site] * rng.uniform(0.5, 2.0, D)
    grad = kernel_dim.potential_grad(cell_key, X, z, params)
    assert set(grad) == SITES[cell_key[1]]

    model = CellGP(torch.as_tensor(X), torch.as_tensor(z)[:, None], cell=CELLS[cell_key]).pyro_model
    potential = initialize_model(jax.random.PRNGKey(0), model.sample).potential_fn
    # Unconstrained: the mean itself, and the logarithm of every other, positive site.
    at = {site: np.asarray(params[site] if site == "mean" else np.log(params[site]), dtype=float)
          for site in grad}
    h = 1e-5
    for site, value in at.items():
        for index in np.ndindex(value.shape):
            step = np.zeros(value.shape)
            step[index] = h
            up, down = (float(potential({**{s: jnp.asarray(v) for s, v in at.items()},
                                         site: jnp.asarray(value + sign * step)})) for sign in (1, -1))
            assert grad[site][index] == pytest.approx((up - down) / (2 * h), rel=1e-5, abs=1e-8)


@pytest.mark.parametrize("cell_key", CELL_KEYS)
def test_likelihood_and_prior_gradients_add_up_to_the_full_one(kernel_dim, cell_key):
    """The prior's part comes from NumPyro's potential of the same model with the observed site hidden."""
    import jax
    import jax.numpy as jnp
    import torch
    from numpyro.handlers import block
    from numpyro.infer.util import potential_energy
    from sagp.gp import CELLS, CellGP

    D, rng = 6, np.random.default_rng(5)
    X, z = kernel_dim.dataset(D, 12, 0)
    params = {**kernel_dim.setting_params(cell_key, D, 0.4, 3), "mean": 0.3, "noise": 0.05}
    for site in ("_a_sq", "_kernel_inv_length_sq", "kernel_ell"):
        if site in params:
            params[site] = params[site] * rng.uniform(0.5, 2.0, D)
    full = kernel_dim.potential_grad(cell_key, X, z, params)
    likelihood = kernel_dim.likelihood_grad(cell_key, X, z, params)
    assert set(likelihood) == set(full) == SITES[cell_key[1]]

    model = CellGP(torch.as_tensor(X), torch.as_tensor(z)[:, None], cell=CELLS[cell_key]).pyro_model
    without_data = block(model.sample, hide=["Y"])
    prior = jax.grad(lambda at: potential_energy(without_data, (), {}, at))(
        {site: jnp.asarray(params[site] if site == "mean" else np.log(params[site]), dtype=float)
         for site in full})
    for site in full:
        np.testing.assert_allclose(likelihood[site] + prior[site], full[site], rtol=1e-8, atol=0)
        assert np.abs(likelihood[site]).max() > 1e-3 and np.abs(prior[site]).max() > 1e-3


def test_the_likelihood_gradient_keeps_values_far_below_rounding(kernel_dim):
    """As the difference of two potentials, or beside the prior's part of order 1, these would be 0."""
    X, z = kernel_dim.dataset(1000, 20, 0)
    params = kernel_dim.setting_params(PL, 1000, 0.5, 1000)
    likelihood = np.abs(kernel_dim.likelihood_grad(PL, X, z, params)["_kernel_inv_length_sq"])
    assert 0 < likelihood.max() < 1e-18
    params = kernel_dim.setting_params(AA, 1000, 0.1, 1000)
    prior_part = (kernel_dim.potential_grad(AA, X, z, params)["kernel_ell"]
                  - kernel_dim.likelihood_grad(AA, X, z, params)["kernel_ell"])
    np.testing.assert_allclose(prior_part, math.log(0.1) / 1.5**2, rtol=1e-8)


def test_the_local_scales_have_no_prior_gradient_in_the_dense_setting(kernel_dim):
    """At a local scale of 1 the half-Cauchy's part of the gradient is 0, so where the kernel has
    collapsed nothing is left; the lengthscale of an amplitude cell keeps its prior's part."""
    X, z = kernel_dim.dataset(1000, 20, 0)
    grad = kernel_dim.potential_grad(PL, X, z, kernel_dim.setting_params(PL, 1000, 0.1, 1000))
    assert np.abs(grad["_kernel_inv_length_sq"]).max() < 1e-12
    grad = kernel_dim.potential_grad(AA, X, z, kernel_dim.setting_params(AA, 1000, 0.1, 1000))
    prior_part = math.log(0.1) / 1.5**2  # of -log LogNormal(0, 1.5) plus the Jacobian, in log ell
    assert np.median(grad["kernel_ell"]) == pytest.approx(prior_part, abs=0.05)


# --- the rows ---


@pytest.mark.parametrize("cell_key", [AA, PL])
def test_rows_columns(kernel_dim, cell_key):
    rows = kernel_dim.kernel_dim_rows(cell_key, 10, 20, 1)
    settings = [row["setting"] for row in rows]
    assert [settings.count(s) for s in ("dense", "sparse", "prior")] == [6, 6, 17]
    stats = [OFFDIAG, "offdiag_mean_over_mean_diag", SHARE, "ig", "ceiling", "ratio", "diag_mean"]
    grads = {f"{kind}__{site}" for site in SITES[cell_key[1]]
             for kind in ("grad_abs_mean", "grad_share_below_1e-12", "grad_lik_abs_mean",
                          "grad_lik_share_below_1e-12")}
    for row in rows:
        assert list(row)[:14] == ["cell", "D", "n", "rep", "setting", "ell0", "draw", *stats]
        assert set(list(row)[14:]) == grads
        assert (row["cell"], row["D"], row["n"], row["rep"]) == ("-".join(cell_key), 10, 20, 1)
    fixed, prior = rows[:12], rows[12:]
    assert [row["ell0"] for row in fixed] == [0.05, 0.1, 0.28, 0.5, 1.0, 2.0] * 2
    assert {row["draw"] for row in fixed} == {""} and {row["ell0"] for row in prior} == {""}
    assert [row["draw"] for row in prior] == [*range(16), "median"]
    for quantity in [*stats, *grads]:
        assert prior[-1][quantity] == pytest.approx(np.median([row[quantity] for row in prior[:-1]]))


def test_a_row_holds_the_statistics_and_gradient_of_its_setting(kernel_dim):
    from prior_draws import prior_draws
    from infogain import kernel_matrix

    X, z = kernel_dim.dataset(10, 20, 1)
    rows = kernel_dim.kernel_dim_rows(PL, 10, 20, 1)
    [row] = [row for row in rows if (row["setting"], row["ell0"]) == ("sparse", 0.28)]
    params = kernel_dim.setting_params(PL, 10, 0.28, 5)
    stats = kernel_dim.offdiag_stats(matrix(kernel_dim, PL, X, 0.28, 5), 0.01)
    assert {q: row[q] for q in stats} == pytest.approx(stats)
    for kind, grad in (("grad", kernel_dim.potential_grad(PL, X, z, params)),
                       ("grad_lik", kernel_dim.likelihood_grad(PL, X, z, params))):
        for site, values in grad.items():
            assert row[f"{kind}_abs_mean__{site}"] == pytest.approx(np.abs(values).mean())
            assert row[f"{kind}_share_below_1e-12__{site}"] == np.mean(np.abs(values) < 1e-12)
    draws = prior_draws(PL, 10, 16, seed=1)
    [row] = [row for row in rows if row["draw"] == 3]
    stats = kernel_dim.offdiag_stats(kernel_matrix("product-lengthscale", X, draws, 3, None),
                                     max(draws["noise"][3], 1e-4))
    assert {q: row[q] for q in stats} == pytest.approx(stats)


def test_a_gradient_that_is_not_finite_has_no_summary(kernel_dim):
    summary = kernel_dim.grad_summary({"a": np.array([0.0, -2.0]), "b": np.array([np.nan, 1.0]),
                                       "c": np.asarray(1e-13)}, "grad")
    assert (summary["grad_abs_mean__a"], summary["grad_share_below_1e-12__a"]) == (1.0, 0.5)
    assert (summary["grad_abs_mean__c"], summary["grad_share_below_1e-12__c"]) == (1e-13, 1.0)
    assert math.isnan(summary["grad_abs_mean__b"]) and math.isnan(summary["grad_share_below_1e-12__b"])


# --- the command line and the tables ---


def test_rows_covers_the_grid_and_the_smoke_scope(kernel_dim, monkeypatch, tmp_path):
    asked = []

    def rows(cell_key, D, n, rep):
        asked.append((cell_key, D, n, rep))
        return [{"cell": "-".join(cell_key), "D": D, "n": n, "rep": rep}]

    monkeypatch.setattr(kernel_dim, "kernel_dim_rows", rows)
    command = ["rows", "--out", str(tmp_path), "--cell", "product-amplitude"]
    assert kernel_dim.main([*command, "--smoke"]) == 0
    assert asked == [(PA, 10, 20, 0), (PA, 10, 100, 0), (PA, 100, 20, 0), (PA, 100, 100, 0)]
    assert len(read(tmp_path / "parts_kernel_dim" / "kernel_dim__product-amplitude.csv")) == 4
    assert not (tmp_path / "parts").exists()  # where `tier_a.py merge` would stop at the file's name
    asked.clear()
    assert kernel_dim.main(command) == 0
    assert len(asked) == len(set(asked)) == 7 * 2 * 10
    assert {D for _, D, _, _ in asked} == {10, 20, 50, 100, 200, 500, 1000}


def part(cell, offdiag, share=0.0, Ds=(10, 100, 1000), n=(20, 100)):
    """Hand-made rows: `offdiag(D, rep)` in every setting, ten repetitions; a prior draw has another
    value than the median row and must not be read, and its first draw at D = 1000 has no factorization."""
    rows = []
    for D in Ds:
        for n_points in n:
            for rep in range(10):
                row = {"cell": cell, "D": D, "n": n_points, "rep": rep, "ell0": "", "draw": "",
                       OFFDIAG: offdiag(D, rep), SHARE: share, "ig": 1.0, "ceiling": 2.0, "ratio": 0.5}
                rows += [{**row, "setting": setting, "ell0": ell0}
                         for setting in ("dense", "sparse") for ell0 in (0.1, 0.5)]
                rows += [{**row, "setting": "prior", "draw": draw, OFFDIAG: 77.0,
                          "ratio": math.nan if D == 1000 and draw == 0 else 0.5} for draw in (0, 1)]
                rows.append({**row, "setting": "prior", "draw": "median"})
    return rows


def write_parts(out, **changes):
    cells = {"additive-amplitude": part("additive-amplitude", lambda D, rep: 0.346 + 0.001 * (rep - 4.5)),
             "additive-lengthscale": part("additive-lengthscale", lambda D, rep: 0.2),
             "product-amplitude": part("product-amplitude", lambda D, rep: 0.3),
             "product-lengthscale": part("product-lengthscale", lambda D, rep: 0.4, share=0.995)}
    for cell, rows in {**cells, **changes}.items():
        if rows:
            common.write_csv(out / "parts_kernel_dim" / f"kernel_dim__{cell}.csv", rows)


def write_stored(out, low, high):
    """`infogain_per_fit` with fits of each cell at t = 20 from `low` to `high`, and others outside."""
    common.write_csv(out / "tables" / "infogain_per_fit.csv", [
        {"family": family, "method": cell, "seed": seed, "t": t,
         OFFDIAG: 9.0 if t != 20 else (low, high)[seed]}
        for family in ("aligned3", "decoupled") for cell in (*common.CELL_DIRS, "dsp_map")
        for seed in (0, 1) for t in (20, 199)])


def checks(out):
    return {(row["check"], row["scope"]): row for row in read(out / "tables" / "crosschecks_kernel_dim.csv")}


def test_merge_and_crosschecks(kernel_dim, tmp_path):
    write_parts(tmp_path)
    write_stored(tmp_path, 0.25, 0.4)
    assert kernel_dim.main(["merge", "--out", str(tmp_path)]) == 0

    merged = read(tmp_path / "tables" / "kernel_dim.csv")
    assert len(merged) == 4 * 3 * 2 * 10 * 7
    assert list(dict.fromkeys(row["cell"] for row in merged)) == list(common.CELL_DIRS)

    table = read(tmp_path / "tables" / "kernel_dim_by_D.csv")
    assert list(table[0]) == ["cell", "D", "n", "setting", "ell0", "quantity", "median", "low", "high",
                              "n_reps"]
    [row] = [row for row in table if row["quantity"] == OFFDIAG and row["setting"] == "sparse" and (
        row["cell"], row["D"], row["n"], row["ell0"]) == ("additive-amplitude", "10", "100", "0.5")]
    expected = common.seed_interval(0.346 + 0.001 * (np.arange(10) - 4.5))
    assert [float(row[c]) for c in ("median", "low", "high")] == pytest.approx(expected)
    assert row["n_reps"] == "10"
    # The prior rows are the medians over the draws, one per repetition, and not the draws.
    prior = [row for row in table if row["setting"] == "prior" and row["quantity"] == OFFDIAG]
    assert len(prior) == 4 * 3 * 2 and all(float(row["median"]) < 1 for row in prior)
    assert {(row["ell0"], row["n_reps"]) for row in prior} == {("", "10")}

    found = checks(tmp_path)
    assert list(next(iter(found.values()))) == ["check", "scope", "value", "expected", "tolerance",
                                                "passed", "note"]
    stored = {cell: found["prior_offdiag_within_stored_range", f"{cell}/D100/n20"]
              for cell in common.CELL_DIRS}
    # Never judged: 0.2 lies below the stored range and 0.3 in it, and both rows only say so.
    assert [stored[cell]["value"] for cell in common.CELL_DIRS[1:3]] == ["0.2", "0.3"]
    for row in stored.values():
        assert (row["expected"], row["passed"]) == ("0.25 to 0.4", "")
        assert "not an identity" in row["note"] and "the 4 stored fits at t = 20" in row["note"]
    row = found["dense_collapse", "product-lengthscale/dense/ell0=0.1/D1000/n100"]
    assert (float(row["value"]), row["passed"]) == (0.995, "1")
    for D in (10, 1000):
        row = found["additive_ratio_flat_in_D", f"additive-amplitude/sparse/ell0=0.5/D{D}/n100"]
        assert (float(row["value"]), row["expected"], row["tolerance"], row["passed"]) == (
            pytest.approx(0.346), "0.346", "0.03", "1")
    row = found["prior_draws_not_finite", "product-amplitude"]
    assert (row["value"], row["passed"]) == ("20", "") and "of 120" in row["note"] and "D = 1000" in row["note"]

    notes = {row["table"]: row["note"] for row in read(tmp_path / "tables" / "notes_kernel_dim.csv")}
    assert set(notes) == {"kernel_dim", "kernel_dim_by_D", "crosschecks_kernel_dim"}
    assert all("xploratory" in note for note in notes.values())


def test_the_checks_fail_on_wrong_numbers(kernel_dim, tmp_path):
    write_parts(tmp_path, **{
        "additive-amplitude": part("additive-amplitude", lambda D, rep: 0.346 if D < 1000 else 0.31),
        "product-lengthscale": part("product-lengthscale", lambda D, rep: 0.4, share=0.98)})
    kernel_dim.main(["merge", "--out", str(tmp_path)])
    found = checks(tmp_path)
    assert found["dense_collapse", "product-lengthscale/dense/ell0=0.1/D1000/n100"]["passed"] == "0"
    assert [found["additive_ratio_flat_in_D", f"additive-amplitude/sparse/ell0=0.5/D{D}/n100"]["passed"]
            for D in (10, 1000)] == ["1", "0"]


def test_checks_that_the_output_does_not_cover_are_not_judged(kernel_dim, tmp_path):
    # The smoke scope of one cell, and no table of the stored fits.
    write_parts(tmp_path, **{cell: None for cell in common.CELL_DIRS[1:]}, **{
        "additive-amplitude": part("additive-amplitude", lambda D, rep: 0.346, Ds=(10, 100))})
    assert kernel_dim.main(["merge", "--out", str(tmp_path)]) == 0
    found = checks(tmp_path)
    row = found["prior_offdiag_within_stored_range", "additive-amplitude/D100/n20"]
    assert (float(row["value"]), row["passed"]) == (pytest.approx(0.346), "")
    assert "infogain_per_fit" in row["note"]
    assert found["prior_offdiag_within_stored_range", "product-lengthscale/D100/n20"]["value"] == ""
    assert found["additive_ratio_flat_in_D", "additive-amplitude/sparse/ell0=0.5/D10/n100"]["passed"] == "1"
    for key in (("additive_ratio_flat_in_D", "additive-amplitude/sparse/ell0=0.5/D1000/n100"),
                ("dense_collapse", "product-lengthscale/dense/ell0=0.1/D1000/n100")):
        assert (found[key]["value"], found[key]["passed"]) == ("", "")
        assert "no D = 1000 in this output" in found[key]["note"] and "smoke" in found[key]["note"]


def test_merge_without_parts_is_refused(kernel_dim, tmp_path):
    with pytest.raises(FileNotFoundError, match="rows"):
        kernel_dim.main(["merge", "--out", str(tmp_path)])
