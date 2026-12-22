"""Tests of `ell_profile.py`: the profiles against SciPy and against NumPyro's own density of the model, and the
tables on hand-made fit records. No test runs NUTS.

`ell_profile` loads jax, numpyro and torch, so it is imported in a fixture, when a test first needs it.
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import multivariate_normal

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

import common  # noqa: E402
import hyper  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:`torch.jit.script` is deprecated:FutureWarning")

AA, AL, PA, PL = CELL_KEYS = [tuple(name.split("-")) for name in common.CELL_DIRS]
N, DIM = 12, 8


@pytest.fixture(scope="module")
def ell_profile():
    import ell_profile

    return ell_profile


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def data(n=N, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(size=(n, DIM))
    z = np.sin(6 * X[:, 0]) + 0.1 * rng.normal(size=n)
    return X, (z - z.mean()) / z.std()


def a_draw(cell_key, a_sq=0.3, D=DIM):
    """Values of every site of the cell; a_sq or rho_j is relevance times the coordinate's local scale."""
    local = np.linspace(0.5, 1.5, D)
    draw = {"mean": np.array(0.2), "noise": np.array(0.03)}
    if cell_key[1] == "amplitude":
        return draw | {"kernel_tausq": np.array(a_sq), "_a_sq": local, "a_sq": a_sq * local,
                       "kernel_ell": np.linspace(0.2, 1.1, D)}
    return draw | {"outputscale": np.array(1.7), "kernel_tausq": np.array(2.0),
                   "_kernel_inv_length_sq": local, "kernel_inv_length_sq": 2.0 * local,
                   "lengthscale": (2.0 * local) ** -0.5}


def model_logs(cell_key, X, z, draw):
    """By sampled site, NumPyro's log density of the cell's model at the draw, `Y` being the likelihood."""
    import jax.numpy as jnp
    import torch
    from numpyro.infer.util import compute_log_probs
    from sagp.gp import CELLS, CellGP

    model = CellGP(torch.as_tensor(X), torch.as_tensor(z)[:, None], cell=CELLS[cell_key]).pyro_model.sample
    logs, _ = compute_log_probs(model, (), {}, {site: jnp.asarray(value) for site, value in draw.items()
                                                if site not in ("a_sq", "kernel_inv_length_sq", "lengthscale")})
    return {site: float(value) for site, value in logs.items()}


# --- the profile ---


def test_profile_flat_when_amplitude_is_zero(ell_profile):
    X, z = data()
    draw = a_draw(AA)
    draw["a_sq"][3] = 0.0
    rows = ell_profile.profile_rows(AA, X, z, draw, 3, ell_profile.GRIDS["amplitude"])
    fit = [row["data_fit"] + row["penalty"] for row in rows]
    assert len(rows) == 41 and max(fit) - min(fit) < 1e-10
    assert ell_profile.flatness(rows)["range_likelihood"] < 1e-10
    assert ell_profile.flatness(rows)["range_log_prior"] > 1  # the prior alone moves with the lengthscale


@pytest.mark.parametrize("cell_key", CELL_KEYS)
def test_profile_varies_when_amplitude_is_large(ell_profile, cell_key):
    # z depends on coordinate 0, and the others have a hundredth of its relevance.
    X, z = data()
    draw = a_draw(cell_key)
    relevance = "a_sq" if cell_key[1] == "amplitude" else "kernel_inv_length_sq"
    draw[relevance] = np.where(np.arange(DIM) == 0, 3.0, 0.03)
    ranges = [ell_profile.flatness(ell_profile.profile_rows(
        cell_key, X, z, draw, j, ell_profile.GRIDS[cell_key[1]]))["range_likelihood"] for j in (0, 1)]
    assert ranges[0] > 4
    if cell_key[1] == "amplitude":  # in the other cells the grid moves the relevance itself
        assert ranges[1] < 0.1 * ranges[0]


@pytest.mark.parametrize("cell_key", CELL_KEYS)
def test_mll_parts_sum_to_gaussian_logpdf(ell_profile, cell_key):
    import infogain

    X, z = data()
    draw = a_draw(cell_key)
    site = ell_profile.MOVED[cell_key[1]]
    [row] = ell_profile.profile_rows(cell_key, X, z, draw, 2, np.array([0.7]))
    moved = {**draw, site: np.where(np.arange(DIM) == 2, 0.7, draw[site])}
    K = infogain.kernel_matrix("-".join(cell_key), X, {k: v[None] for k, v in moved.items()}, 0, None)
    # BoTorch's model adds 1e-4 to the site `noise`.
    expected = multivariate_normal.logpdf(z, np.full(N, 0.2), K + (0.03 + 1e-4) * np.eye(N))
    total = row["data_fit"] + row["penalty"]
    assert total - 0.5 * N * math.log(2 * math.pi) == pytest.approx(expected, abs=1e-8)
    white = np.linalg.solve(K + (0.03 + 1e-4) * np.eye(N), z - 0.2)
    assert row["data_fit"] == pytest.approx(-0.5 * (z - 0.2) @ white, abs=1e-8)
    assert row["value"] == pytest.approx(total + row["log_prior"], abs=1e-12)


@pytest.mark.parametrize("cell_key", CELL_KEYS)
def test_the_profile_is_the_models_own_density_along_one_parameter(ell_profile, cell_key):
    # The local scale moves with rho_j, at a fixed global scale. Constants along the grid may differ.
    X, z = data()
    draw, grid = a_draw(cell_key), np.array([0.06, 0.9, 11.0])
    rows = ell_profile.profile_rows(cell_key, X, z, draw, 5, grid)
    totals = []
    for row, value in zip(rows, grid):
        at = {site: np.array(values) for site, values in draw.items()}
        if cell_key[1] == "amplitude":
            at["kernel_ell"][5] = value
        else:
            at["_kernel_inv_length_sq"][5] = value / draw["kernel_tausq"]
        logs = model_logs(cell_key, X, z, at)
        assert row["data_fit"] + row["penalty"] - 0.5 * N * math.log(2 * math.pi) == pytest.approx(
            logs["Y"], abs=1e-8)
        totals.append(sum(logs.values()))
    assert np.diff([row["value"] for row in rows]) == pytest.approx(np.diff(totals), abs=1e-8)


def test_a_matrix_without_a_factorization_gives_nan(ell_profile):
    rows = ell_profile.profile_rows(AA, *data(), {**a_draw(AA), "noise": np.array(-5.0)}, 0,
                                    np.array([0.5, 1.0]))
    assert all(math.isnan(row["data_fit"]) and math.isfinite(row["log_prior"]) for row in rows)
    assert math.isnan(ell_profile.flatness(rows)["range_likelihood"])


def test_flatness_is_the_range_over_the_grid(ell_profile):
    rows = [{"data_fit": a, "penalty": b, "log_prior": c} for a, b, c in ((1, -1, 0), (4, -2, -3), (2, -5, 1))]
    assert ell_profile.flatness(rows) == {"range_likelihood": 5.0, "range_log_prior": 4.0}


@pytest.mark.parametrize("cell_key", CELL_KEYS)
def test_the_log_joint_density_is_that_of_the_unconstrained_coordinates(ell_profile, cell_key):
    # Every sampled site but `mean` is positive and sampled as its log, whose Jacobian is the value itself.
    X, z = data()
    draws = [a_draw(cell_key, 0.3), a_draw(cell_key, 0.01)]
    draws[1]["noise"] = np.array(0.5)
    stacked = {site: np.stack([draw[site] for draw in draws]) for site in draws[0]}
    expected = []
    for draw in draws:
        logs = model_logs(cell_key, X, z, draw)
        jacobian = sum(np.log(draw[site]).sum() for site in logs if site not in ("Y", "mean"))
        expected.append(sum(logs.values()) + jacobian)
    assert ell_profile.log_joint(cell_key, X, z, stacked) == pytest.approx(expected, abs=1e-8)


def test_profile_grid_and_roles(ell_profile):
    from synthobj.families import make_family

    ell, rho = ell_profile.GRIDS["amplitude"], ell_profile.GRIDS["lengthscale"]
    assert len(ell) == len(rho) == 41
    assert (ell[0], ell[-1], rho[0], rho[-1]) == pytest.approx((0.05, 20, 1e-4, 1e2))
    for grid in (ell, rho):
        assert np.allclose(np.diff(np.log(grid)), np.log(grid[-1] / grid[0]) / 40)
    assert ell_profile.MOVED == {"amplitude": "kernel_ell", "lengthscale": "kernel_inv_length_sq"}

    # decoupled, seed 0: a share of 0.21 on 9 and 50, with lengthscale 1.5, and on 76 and 91, with 0.08.
    assert ell_profile.chosen_coordinates(make_family("decoupled", 0).labels) == {"active": 76, "inactive": 0}
    # seed 8: 13 and 86 with 0.08, 38 and 43 with 1.5; 10 and 12 have a share of 0.04.
    assert ell_profile.chosen_coordinates(make_family("decoupled", 8).labels)["active"] == 13
    for seed in range(10):
        labels = make_family("decoupled", seed).labels
        j = ell_profile.chosen_coordinates(labels)["active"]
        assert (labels.s[j], labels.ell[j]) == (0.21, 0.08)


def test_a_tie_in_share_goes_to_the_shortest_lengthscale_then_to_the_first(ell_profile):
    class Labels:
        S = (0, 1, 3, 4, 5)
        s = np.array([0.1, 0.3, 0.0, 0.3 - 1e-13, 0.3, 0.0])
        ell = np.array([0.01, 1.5, np.nan, 0.08, 0.08, 0.5])  # 0 is the roughest, with a smaller share

    assert ell_profile.chosen_coordinates(Labels) == {"active": 3, "inactive": 2}
    Labels.s = np.array([0.1, 0.4, 0.0, 0.3, 0.3, 0.0])  # without a tie the lengthscale does not count
    assert ell_profile.chosen_coordinates(Labels)["active"] == 1


# --- the draws against the prior ---


def test_within_contraction_on_constructed_draws(ell_profile):
    rng = np.random.default_rng(0)
    assert ell_profile.within_contraction(np.ones((16, 3)), "kernel_ell") == 1.0
    log_draws = np.log(rng.lognormal(0, 1.5, size=(20_000, 5)))
    assert abs(ell_profile.within_contraction(log_draws, "kernel_ell")) < 0.03
    log_draws = np.log(np.abs(rng.standard_cauchy(size=(20_000, 5))))
    assert abs(ell_profile.within_contraction(log_draws, "_a_sq")) < 0.04
    assert ell_profile.within_contraction(log_draws, "_kernel_inv_length_sq") == \
        ell_profile.within_contraction(log_draws, "_a_sq")
    # Unbiased variances 0.5, 4.5 and 2: the median coordinate has 2, whatever the coordinates' levels.
    log_draws = np.array([[0.0, 7.0, 0.0], [1.0, 10.0, 2.0]])
    assert ell_profile.within_contraction(log_draws, "kernel_ell") == pytest.approx(1 - 2 / 2.25)


def write_fit(root, family, cell, seed, n, status="excluded", D=DIM, change=lambda draws, labels: None):
    """A record as `sobol_fits.py` writes it, whose 16 draws are the prior's unless `change` edits them."""
    import sobol_fits
    from prior_draws import prior_draws
    from synthobj.families import make_family

    objective = make_family(family, seed, D=D)
    X, z, _, _ = sobol_fits.design(objective, n, seed)
    draws = {site: values.copy()  # a view of jax memory is read-only
             for site, values in prior_draws(tuple(cell.split("-")), D, 16, seed=100 * seed + n).items()}
    change(draws, objective.labels)
    folder = root / family / cell / f"seed{seed:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f"n{n:03d}.npz", X=X, z=z, diag_r_hat_max=1.4, **draws)
    rows = read(folder / "fits.csv") if (folder / "fits.csv").exists() else []
    common.write_csv(folder / "fits.csv", [*rows, {
        "family": family, "cell": cell, "seed": seed, "n": n, "status": status}])
    return folder


def test_the_readouts_of_a_fit_by_group(ell_profile, tmp_path):
    def change(draws, labels):
        # Each active coordinate is pinned, at values far apart; the inactive ones keep the prior's draws.
        draws["kernel_ell"][:, labels.active] = np.exp([-6.0, 0.0, 6.0])

    folder = write_fit(tmp_path, "aligned3", "additive-amplitude", 0, 30, D=40, change=change)
    write_fit(tmp_path, "aligned3", "additive-amplitude", 0, 60, "ok", D=40)
    rows = ell_profile.lengthscale_vs_n_rows(folder)
    assert [(row["n"], row["group"], row["site"]) for row in rows] == [
        (n, group, site) for n in (30, 60) for group in ("active", "inactive")
        for site in ("kernel_ell", "_a_sq")]
    by_key = {(row["n"], row["group"], row["site"]): row for row in rows}
    pinned = by_key[30, "active", "kernel_ell"]
    # Ruling R36: pooled, the spread between the coordinates hides that each is pinned.
    assert pinned["contraction"] < -5 and pinned["within_contraction"] == 1.0 and pinned["within_sd"] == 0.0
    free = by_key[30, "inactive", "kernel_ell"]
    assert abs(free["contraction"]) < 0.25 and abs(free["within_contraction"]) < 0.25 and free["ks"] < 0.1
    assert free["within_sd"] == pytest.approx(1.5, abs=0.2)
    assert {key[0]: row["share_fits_ok"] for key, row in by_key.items()} == {30: 0.0, 60: 1.0}

    from prior_draws import prior_draws
    with np.load(folder / "n060.npz") as record:
        log_draws = np.log(record["_a_sq"])
    log_prior = np.log(prior_draws(AA, 40, 512, 0)["_a_sq"]).ravel()
    from synthobj.families import make_family
    active = make_family("aligned3", 0, D=40).labels.active
    expected = hyper.pooled_stats(log_draws[:, ~active].ravel(), log_prior)
    found = by_key[60, "inactive", "_a_sq"]
    assert {name: found[name] for name in expected} == expected


def test_a_lengthscale_cell_has_its_local_scale_alone(ell_profile, tmp_path):
    folder = write_fit(tmp_path, "aligned3", "product-lengthscale", 0, 30)
    assert {row["site"] for row in ell_profile.lengthscale_vs_n_rows(folder)} == {"_kernel_inv_length_sq"}


# --- the checks ---


def fits_table(ell_profile, excluded, seeds=10):
    """The rows of 320 fits, of which `excluded` of the ten seeds are excluded at n = 200, none before."""
    return [{"family": family, "cell": cell, "seed": str(seed), "n": str(n),
             "status": "excluded" if n == 200 and seed < excluded else "ok"}
            for family in ("aligned3", "decoupled") for cell in common.CELL_DIRS
            for seed in range(seeds) for n in (30, 60, 100, 200)]


def stored_table(share):
    """`sampler_per_fit`: at t = 199 the given share of 20 fits is excluded, at t = 198 the opposite."""
    return [{"family": family, "method": cell, "seed": str(seed), "t": str(t),
             "excluded": str(float((seed < 20 * share) == (t == 199)))}
            for family in ("aligned3", "decoupled", "aligned10") for cell in common.CELL_DIRS
            for seed in range(20) for t in (198, 199)]


def test_crosschecks(ell_profile):
    fits = fits_table(ell_profile, 6)
    rows = ell_profile.crosscheck_rows(fits, stored_table(0.75), subset=False)
    assert list(rows[0]) == ["check", "scope", "value", "expected", "tolerance", "passed", "note"]
    found, *shares = rows
    assert (found["check"], found["value"], found["expected"], found["passed"]) == ("fits_found", 320, 320, 1)
    assert len(shares) == 8 and {row["check"] for row in shares} == {"excluded_share_matches_stored_runs"}
    assert [row["scope"] for row in shares][:2] == ["aligned3/additive-amplitude", "aligned3/additive-lengthscale"]
    for row in shares:  # 0.6 against 0.75: on the edge of the tolerance
        assert (row["value"], row["expected"], row["tolerance"], row["passed"]) == (0.6, 0.75, 0.15, 1)
        assert "steps of 0.1" in row["note"]
    assert {row["passed"] for row in ell_profile.crosscheck_rows(fits, stored_table(0.8), subset=False)[1:]} == {0}

    # A missing fit fails the count, unless a subset was asked for.
    assert ell_profile.crosscheck_rows(fits[1:], [], subset=False)[0]["passed"] == 0
    partial = ell_profile.crosscheck_rows(fits[:3], stored_table(0.5), subset=True)
    assert partial[0]["value"] == 3 and {row["passed"] for row in partial} == {""}
    # Without Tier A's table the share stands there and is not judged.
    absent = ell_profile.crosscheck_rows(fits, [], subset=False)[1:]
    assert {(row["value"], row["expected"], row["passed"]) for row in absent} == {(0.6, "", "")}
    assert all("sampler_per_fit.csv" in row["note"] for row in absent)


def test_the_notes_of_the_profiles_say_that_the_grids_differ_by_cell(ell_profile):
    for name in ("profile", "profile_flatness", "profile_flatness_summary"):
        assert ("lengthscales of 0.05 to 20 in the amplitude cells and of 0.1 to 100 in the lengthscale cells"
                in ell_profile.NOTES[name])
    rho = ell_profile.GRIDS["lengthscale"]
    assert (rho[[-1, 0]] ** -0.5).tolist() == pytest.approx([0.1, 100.0])
    assert ell_profile.GRIDS["amplitude"][[0, -1]].tolist() == pytest.approx([0.05, 20.0])


def test_a_fit_that_raised_is_missing_and_counts_as_excluded(ell_profile):
    # The stored runs give a fit that raised the status `excluded`.
    fits = fits_table(ell_profile, 6)
    raised = [{**row, "status": "error"} if (row["family"], row["cell"], row["seed"], row["n"]) == (
        "aligned3", "additive-amplitude", "9", "200") else row for row in fits]
    found, first, *others = ell_profile.crosscheck_rows(raised, stored_table(0.75), subset=False)
    assert (found["value"], found["passed"]) == (319, 0)
    assert "1 raised: aligned3/additive-amplitude/seed09 n=200" in found["note"]
    assert first["value"] == 0.7 and {row["value"] for row in others} == {0.6}
    assert "raised" not in ell_profile.crosscheck_rows(fits, [], subset=False)[0]["note"]


def test_the_command_counts_a_fit_that_raised(ell_profile, tmp_path):
    fits, tables = tmp_path / "fits", tmp_path / "out" / "tables"
    folder = write_fit(fits, "aligned3", "product-lengthscale", 0, 30, "ok")
    common.write_csv(folder / "fits.csv", [*read(folder / "fits.csv"), {
        "family": "aligned3", "cell": "product-lengthscale", "seed": 0, "n": 60, "status": "error"}])
    assert ell_profile.main(["--fits", str(fits), "--out", str(tmp_path / "out")]) == 0
    found = read(tables / "crosschecks_sobol_fits.csv")[0]
    assert (found["value"], found["passed"]) == ("1", "0")
    assert "1 raised: aligned3/product-lengthscale/seed00 n=60" in found["note"]
    assert {row["n"] for row in read(tables / "profile.csv")} == {"30"}
    assert {row["share_fits_ok"] for row in read(tables / "lengthscale_vs_n.csv")} == {"1.0"}


def test_guard(ell_profile, tmp_path):
    write_fit(tmp_path / "fits", "aligned3", "additive-amplitude", 0, 30)
    for out in (tmp_path / "fits", tmp_path / "fits" / "out"):
        with pytest.raises(ValueError, match="only read"):
            ell_profile.main(["--fits", str(tmp_path / "fits"), "--out", str(out)])
    assert not list((tmp_path / "fits").rglob("tables"))


def test_without_any_fit_nothing_is_written(ell_profile, tmp_path):
    with pytest.raises(FileNotFoundError, match="no fit"):
        ell_profile.main(["--fits", str(tmp_path / "fits"), "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


# --- the tables ---


def test_the_tables(ell_profile, tmp_path, monkeypatch):
    from synthobj.families import make_family

    monkeypatch.setattr(ell_profile, "GRIDS", {kind: grid[::5] for kind, grid in ell_profile.GRIDS.items()})
    fits, out = tmp_path / "fits", tmp_path / "out"

    def off(draws, labels):
        # Coordinate j of the inactive role has no amplitude, so its profile is flat.
        draws["a_sq"][:, ~labels.active] = 0.0

    for seed, status in enumerate(("ok", "excluded", "excluded")):
        write_fit(fits, "aligned3", "additive-amplitude", seed, 30, status, change=off)
    write_fit(fits, "decoupled", "product-lengthscale", 0, 30, D=12)
    assert ell_profile.main(["--fits", str(fits), "--out", str(out), "--subset"]) == 0
    tables = out / "tables"
    assert sorted(path.stem for path in tables.iterdir()) == [
        "crosschecks_sobol_fits", "lengthscale_vs_n", "notes_sobol_fits", "profile", "profile_flatness",
        "profile_flatness_summary"]

    profile = read(tables / "profile.csv")
    assert list(profile[0]) == ["family", "cell", "seed", "n", "role", "j", "true_ell", "true_share", "grid_value",
                                "value", "data_fit", "penalty", "log_prior", "share_fits_ok"]
    assert len(profile) == 4 * 2 * 9
    labels = make_family("aligned3", 1, D=DIM).labels
    chosen = {(row["role"], row["j"]) for row in profile if (row["family"], row["seed"]) == ("aligned3", "1")}
    assert chosen == {("active", str(labels.S[0])),
                      ("inactive", str(min(set(range(DIM)) - set(labels.S))))}

    for table in (profile, read(tables / "profile_flatness.csv")):  # the objective's own numbers
        assert {(row["family"], row["role"], row["true_ell"], row["true_share"]) for row in table} == {
            ("aligned3", "active", "0.5", str(1 / 3)), ("decoupled", "active", "0.08", "0.21"),
            ("aligned3", "inactive", "", ""), ("decoupled", "inactive", "", "")}

    # The profiled draw is the one of largest log joint density, and `own_*` are its own numbers.
    with np.load(fits / "aligned3" / "additive-amplitude" / "seed01" / "n030.npz") as record:
        record = dict(record)
    X, z = record.pop("X"), record.pop("z")
    record.pop("diag_r_hat_max")
    best = int(np.argmax(ell_profile.log_joint(AA, X, z, record)))
    flat = read(tables / "profile_flatness.csv")
    row = next(row for row in flat if (row["seed"], row["role"]) == ("1", "active"))
    assert float(row["own_value"]) == record["kernel_ell"][best, labels.S[0]]
    draw = {site: values[best] for site, values in record.items()}
    [own] = ell_profile.profile_rows(AA, X, z, draw, labels.S[0], np.array([float(row["own_value"])]))
    assert float(row["own_data_fit"]) == pytest.approx(own["data_fit"])
    assert float(row["own_penalty"]) == pytest.approx(own["penalty"])
    assert float(row["own_log_prior"]) == pytest.approx(own["log_prior"])

    summary = read(tables / "profile_flatness_summary.csv")
    assert list(summary[0]) == ["family", "cell", "n", "role", "quantity", "median", "low", "high", "n_seeds",
                                "share_fits_ok"]
    ranges = {(row["role"], row["quantity"]): row for row in summary if row["family"] == "aligned3"}
    assert float(ranges["inactive", "range_likelihood"]["median"]) < 1e-9
    assert float(ranges["active", "range_likelihood"]["median"]) > 0
    per_seed = [float(row["range_likelihood"]) for row in flat
                if (row["family"], row["role"]) == ("aligned3", "active")]
    assert float(ranges["active", "range_likelihood"]["median"]) == pytest.approx(np.median(per_seed))
    assert float(ranges["active", "range_likelihood"]["low"]) == pytest.approx(
        common.seed_interval(np.array(per_seed))[1])

    by_n = read(tables / "lengthscale_vs_n.csv")
    assert list(by_n[0]) == ["family", "cell", "n", "group", "site", "quantity", "median", "low", "high",
                             "n_seeds", "share_fits_ok"]
    assert {row["quantity"] for row in by_n} == {"contraction", "ks", "shift", "within_sd", "within_contraction"}
    for table in (summary, by_n):  # a share of fits, not a median of zeros and ones
        assert {(row["family"], row["n_seeds"], round(float(row["share_fits_ok"]), 3)) for row in table} == {
            ("aligned3", "3", 0.333), ("decoupled", "1", 0.0)}

    notes = {row["table"]: row["note"] for row in read(tables / "notes_sobol_fits.csv")}
    assert set(notes) == {path.stem for path in tables.iterdir()} - {"notes_sobol_fits"}
    assert all("xploratory" in note and "posterior" not in note for note in notes.values())
    assert "roughest" in notes["profile"] and "most favourable" in notes["profile"]
    assert "16" in notes["lengthscale_vs_n"] and "biased" in notes["lengthscale_vs_n"]
