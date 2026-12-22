"""Lengthscales on Sobol designs: draws against the prior, and profiles of the density (exploratory, C2 b).

    python ell_profile.py --fits FITS --out OUT [--subset]

reads the fits that `sobol_fits.py` wrote under FITS and writes to `OUT/tables/` the tables `lengthscale_vs_n`,
`profile`, `profile_flatness`, `profile_flatness_summary`, `crosschecks_sobol_fits` and `notes_sobol_fits`. OUT
must not lie in FITS. The analysis is exploratory, outside the preregistered SQ1 to SQ3, and tests the claim
UD-ell, that the prior alone determines the lengthscale of an inactive coordinate, on data that no acquisition
chose. `--subset`, for a smoke run, leaves the cross-checks unjudged.

The profiles are the analogue of Papenmeier et al. (2025), Figures 6 and 7. A fit is represented by the draw it
kept that has the largest log joint density, in the unconstrained coordinates NUTS moves in. Along a grid of
one coordinate's lengthscale parameter, everything else held at that draw, the rows are, with K the kernel
matrix plus the noise variance and r = z - mean:

- `data_fit` = -r' K^-1 r / 2 and `penalty` = -log det K / 2. Their sum is the log marginal likelihood of the
  density NUTS sampled, up to the constant -n log(2 pi) / 2;
- `log_prior`, the log density of the moved parameter itself, not of its logarithm;
- `value`, the sum of the three.

What moves with the grid value, per cell. Every other site, and every other coordinate, is fixed:

| cells | grid | moves in the kernel | the one prior term that moves |
|---|---|---|---|
| amplitude | kernel_ell_j, 0.05 to 20 | ell_j; the amplitude a_sq_j is fixed | LogNormal(0, 1.5) at ell_j |
| lengthscale | rho_j = kernel_inv_length_sq_j, 1e-4 to 1e2 | ell_j = rho_j^-0.5; outputscale is fixed | half-Cauchy(kernel_tausq) at rho_j |

In a lengthscale cell rho_j is the global scale kernel_tausq times the local scale. The global scale is held
fixed, so the local scale moves in proportion to rho_j; the density of rho_j given the global scale is the local
scale's half-Cauchy(1) up to a constant along the grid. In those cells rho_j is also the coordinate's relevance,
and there is no lengthscale apart from it.

"Active" is the objective's own S. The profiled active coordinate is, among those of S with the largest
ground-truth share, the one with the shortest true lengthscale, then the first (ruling R41). The largest shares
tie on both families, so the lengthscale and the index decide. It is the coordinate that the data determine
best, the most favourable case for identifying a lengthscale. The inactive one is the first outside S.
"""
from __future__ import annotations

import argparse
import functools
import math
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from jax.scipy.linalg import solve_triangular
from numpyro.infer.util import potential_energy, unconstrain_fn

HERE = Path(__file__).resolve().parent
for path in (str(HERE), str(HERE.parents[1])):
    if path not in sys.path:
        sys.path.insert(0, path)

import common  # noqa: E402
import hyper  # noqa: E402
import infogain  # noqa: E402
import kernel_dim  # noqa: E402
import sobol_fits  # noqa: E402
import tier_a  # noqa: E402
from prior_draws import prior_draws  # noqa: E402
from sagp.gp import CELLS, ELL_PRIOR, MIN_INFERRED_NOISE_LEVEL, CellKey  # noqa: E402
from synthobj.families import make_family  # noqa: E402

# By the cell's kind of sparsity: the site whose entry j moves, and the values it takes.
MOVED = {"amplitude": "kernel_ell", "lengthscale": "kernel_inv_length_sq"}
GRIDS = {"amplitude": np.geomspace(0.05, 20.0, 41), "lengthscale": np.geomspace(1e-4, 1e2, 41)}

EXPECTED_FITS = (len(sobol_fits.FAMILIES) * len(common.CELL_DIRS) * len(sobol_fits.SEEDS)
                 * len(sobol_fits.NS))
CHECK_N, CHECK_T, SHARE_TOLERANCE = 200, 199, 0.15
RANGES = ("range_likelihood", "range_log_prior")
READOUTS = ("contraction", "ks", "shift", "within_sd", "within_contraction")

_DRAWS = ("The draws are those the fits kept, on Sobol designs and not from the BO runs. share_fits_ok is the "
          "share of the fits behind a row that passed the convergence check.")
_ROLES = ("active is the roughest of the coordinates with the largest ground-truth share: the shortest true "
          "lengthscale, then the first index. The data determine it best, so it shows the most favourable case "
          "for identifying a lengthscale, and not a typical active coordinate. inactive is the first coordinate "
          "outside S. true_ell and true_share, where given, are the objective's own, and empty for inactive.")
_GRIDS = ("The grid covers lengthscales of 0.05 to 20 in the amplitude cells and of 0.1 to 100 in the lengthscale "
          "cells, so a range over it compares the roles within a cell, not one cell with another.")
NOTES = {
    "lengthscale_vs_n": "Exploratory. The draws of a lengthscale or local scale against its prior, on the log "
                        f"scale, by the size n of the design. {_DRAWS} contraction, ks and shift pool the "
                        "coordinates of a group, so the spread between coordinates counts there; "
                        "within_contraction is 1 minus the variance over one coordinate's draws over that of "
                        "the prior, median over the group's coordinates. A fit keeps 16 autocorrelated draws, so "
                        "the variance within a coordinate is biased low and within_contraction high, by the same "
                        "amount for every group as far as their chains are equally autocorrelated: read the "
                        "contrast between the groups, not the level.",
    "profile": "Exploratory. Data fit, complexity penalty and log prior along one coordinate's lengthscale "
               "parameter (kernel_ell, or kernel_inv_length_sq in the lengthscale cells), all else fixed at the "
               f"fit's kept draw of largest log joint density. {_GRIDS} {_DRAWS} {_ROLES}",
    "profile_flatness": "Exploratory. The range over the grid of data_fit + penalty and of log_prior, one row "
                        "per profile of the table profile. own_* are the parameter's value in the profiled draw "
                        f"and the three parts there. {_GRIDS} {_DRAWS} {_ROLES}",
    "profile_flatness_summary": f"Exploratory. The two ranges of profile_flatness over the seeds. {_GRIDS} "
                                f"{_DRAWS} {_ROLES}",
    "crosschecks_sobol_fits": "Checks of the exploratory fits on Sobol designs; passed is empty where a check "
                              "does not apply.",
}


# --- the profile ---


def log_joint(cell_key: CellKey, X: np.ndarray, z: np.ndarray, draws: dict[str, np.ndarray]) -> np.ndarray:
    """Per draw, the log joint density (S,) of the cell's model on X (n, D) and z (n,).

    It is minus NumPyro's potential energy, so the density of the unconstrained coordinates. `draws` holds the
    sites' own values with leading dimension S; deterministic sites in it are not read.
    """
    model, sampled = kernel_dim.cell_model(cell_key, X, z)
    values = []
    for s in range(len(draws["mean"])):
        params = {site: jnp.asarray(draws[site][s], dtype=jnp.float64) for site in sampled}
        with jax.disable_jit():  # as in `profile_rows`
            values.append(-float(potential_energy(model, (), {}, unconstrain_fn(model, (), {}, params))))
    return np.array(values)


def _log_prior(cell_key: CellKey, draw: dict[str, np.ndarray], grid: np.ndarray) -> np.ndarray:
    prior = (dist.LogNormal(*ELL_PRIOR) if cell_key[1] == "amplitude"
             else dist.HalfCauchy(float(draw["kernel_tausq"])))
    return np.asarray(prior.log_prob(jnp.asarray(grid, dtype=jnp.float64)))


def profile_rows(
    cell_key: CellKey, X: np.ndarray, z: np.ndarray, draw: dict[str, np.ndarray], j: int, grid: np.ndarray
) -> list[dict]:
    """One row per value of `grid` for entry j of the cell's lengthscale parameter; see the module docstring.

    `draw` holds one draw's sites, vectors (D,) and scalars. `data_fit` and `penalty` are NaN where K has no
    Cholesky factorization in floating point.
    """
    site = MOVED[cell_key[1]]
    residual = jnp.asarray(z - draw["mean"], dtype=jnp.float64)
    noise = (float(draw["noise"]) + MIN_INFERRED_NOISE_LEVEL) * jnp.eye(len(z))  # as BoTorch's model adds it
    rows = []
    for grid_value, log_prior in zip(grid, _log_prior(cell_key, draw, grid)):
        moved = np.array(draw[site])
        moved[j] = grid_value
        params = {name: value[None] for name, value in {**draw, site: moved}.items()}
        # Compiled, the amplitude cells' kernels take several times longer on a CPU than op by op.
        with jax.disable_jit():
            K = infogain.kernel_matrix(kernel_dim.cell_name(cell_key), X, params, 0, None)
        chol = jnp.linalg.cholesky(K + noise)
        white = solve_triangular(chol, residual, lower=True)
        data_fit, penalty = float(-0.5 * white @ white), float(-jnp.log(jnp.diag(chol)).sum())
        rows.append({"grid_value": float(grid_value), "value": data_fit + penalty + float(log_prior),
                     "data_fit": data_fit, "penalty": penalty, "log_prior": float(log_prior)})
    return rows


def flatness(rows: list[dict]) -> dict[str, float]:
    """The range over the grid of `data_fit + penalty` and of `log_prior`, NaN if any value is."""
    likelihood = [row["data_fit"] + row["penalty"] for row in rows]
    return {"range_likelihood": float(np.ptp(likelihood)),
            "range_log_prior": float(np.ptp([row["log_prior"] for row in rows]))}


def chosen_coordinates(labels) -> dict[str, int]:
    """The profiled coordinates by role, from an objective's `synthobj` labels (ruling R41)."""
    shares = np.asarray(labels.s)  # (D,), as is `labels.ell`
    largest = np.flatnonzero(shares >= shares.max() - 1e-12)
    return {"active": int(largest[np.argmin(np.asarray(labels.ell)[largest])]),
            "inactive": min(set(range(len(shares))) - set(labels.S))}


# --- one fit ---


@functools.cache
def _labels(family: str, seed: int, D: int):
    return make_family(family, seed, D=D).labels


@functools.cache
def _log_prior_draws(cell_key: CellKey, D: int) -> dict[str, np.ndarray]:
    """The logs of 512 prior draws, those that Tier A compares with, of the cell's sites of `PRIOR_LOG_SD`."""
    draws = prior_draws(cell_key, D, n=512, seed=0)
    return {site: np.log(draws[site]).ravel() for site in hyper.PRIOR_LOG_SD if site in draws}


def load_fit(
    fit_dir: Path, row: dict[str, str]
) -> tuple[dict, CellKey, np.ndarray, np.ndarray, dict[str, np.ndarray], object]:
    """The identity of a fit of `sobol_fits.read_fits`, its cell, X, z and draws, and the objective's labels."""
    cell_key = tuple(row["cell"].split("-"))
    with np.load(sobol_fits.npz_path(fit_dir, int(row["n"]))) as data:
        X, z = data["X"], data["z"]
        draws = {site: data[site] for site in CELLS[cell_key].sites}
    identity = {"family": row["family"], "cell": row["cell"], "seed": int(row["seed"]), "n": int(row["n"])}
    return identity, cell_key, X, z, draws, _labels(row["family"], int(row["seed"]), X.shape[1])


def fit_profiles(fit_dir: Path, row: dict[str, str]) -> tuple[list[dict], list[dict]]:
    """One fit's rows of `profile` and of `profile_flatness`, for its two roles."""
    identity, cell_key, X, z, draws, labels = load_fit(fit_dir, row)
    best = int(np.nanargmax(log_joint(cell_key, X, z, draws)))
    draw = {site: values[best] for site, values in draws.items()}
    ok = {"share_fits_ok": float(row["status"] == "ok")}
    profiles, flat = [], []
    for role, j in chosen_coordinates(labels).items():
        active = role == "active"
        key = {**identity, "role": role, "j": j, "true_ell": float(labels.ell[j]) if active else "",
               "true_share": float(labels.s[j]) if active else ""}
        rows = profile_rows(cell_key, X, z, draw, j, GRIDS[cell_key[1]])
        [own] = profile_rows(cell_key, X, z, draw, j, draw[MOVED[cell_key[1]]][[j]])
        profiles += [{**key, **values, **ok} for values in rows]
        flat.append({**key, **flatness(rows), "own_value": own["grid_value"],
                     **{f"own_{part}": own[part] for part in ("data_fit", "penalty", "log_prior")}, **ok})
    return profiles, flat


def within_contraction(log_draws: np.ndarray, site: str) -> float:
    """Ruling R36: 1 minus the variance of a coordinate's log draws over the prior's, median over coordinates.

    `log_draws` is (draws, coordinates). It is near 0 for a parameter left at its prior and 1 for one that the
    data fix, and unlike `hyper.pooled_stats` it does not see how far apart the coordinates lie.
    """
    return float(np.median(1.0 - log_draws.var(axis=0, ddof=1) / hyper.PRIOR_LOG_SD[site] ** 2))


def lengthscale_vs_n_rows(fit_dir: Path) -> list[dict]:
    """One seed's fits of a cell: per n, group of coordinates and site of `hyper.PRIOR_LOG_SD`, the readouts of
    `hyper.contraction_rows` for that one fit, and `within_contraction`."""
    rows = []
    for row in sobol_fits.read_fits(fit_dir).values():
        identity, cell_key, X, _, draws, labels = load_fit(fit_dir, row)
        for group, mask in (("active", labels.active), ("inactive", ~labels.active)):
            for site, log_prior in _log_prior_draws(cell_key, X.shape[1]).items():
                log_draws = np.log(draws[site][:, mask])
                rows.append({**identity, "group": group, "site": site,
                             **hyper.pooled_stats(log_draws.ravel(), log_prior),
                             "within_sd": hyper._within_sd([log_draws]),
                             "within_contraction": within_contraction(log_draws, site),
                             "share_fits_ok": float(row["status"] == "ok")})
    return rows


# --- the tables ---


def summarize(rows: list[dict], by: tuple[str, ...], quantities: tuple[str, ...]) -> list[dict]:
    """`hyper.summarize` over the seeds per family, cell and `by`, whose first entry is n.

    `share_fits_ok` is a column here, the share of the seeds' fits that passed: each seed has one fit, so a
    median over the seeds would be 0 or 1.
    """
    passed: dict[tuple, dict[int, float]] = {}
    for row in rows:
        passed.setdefault((row["family"], row["cell"], row["n"]), {})[row["seed"]] = row["share_fits_ok"]
    table = hyper.summarize([{**row, "method": row["cell"]} for row in rows], ("family", "method", *by),
                            quantities)
    return [{**{"cell" if column == "method" else column: value for column, value in row.items()},
             "share_fits_ok": float(np.mean(list(passed[row["family"], row["method"], row["n"]].values())))}
            for row in table]


def _share_excluded(flags: list[bool]) -> float:
    return float(np.mean(flags)) if flags else math.nan


def crosscheck_rows(fits: list[dict[str, str]], stored: list[dict[str, str]], subset: bool) -> list[dict]:
    """The count of fits, and per family and cell the share excluded at n = 200 against the stored runs' at
    t = 199. `fits` holds rows of `fits.csv` and `stored` those of Tier A's `sampler_per_fit`.

    A fit that raised is not found, and counts as excluded, the status the BO loop gives a fit that raised
    twice."""
    raised = [f"{row['family']}/{row['cell']}/seed{int(row['seed']):02d} n={row['n']}" for row in fits
              if row["status"] == sobol_fits.ERROR]
    n_found = len(fits) - len(raised)
    checks = [tier_a._check(
        "fits_found", "all", n_found, EXPECTED_FITS, 0, None if subset else n_found == EXPECTED_FITS,
        "fits with a row and an npz" + (f"; {len(raised)} raised: {', '.join(raised)}" if raised else "")
        + ("; a subset was asked for, so not judged" if subset else ""))]
    for family in sobol_fits.FAMILIES:
        for cell in common.CELL_DIRS:
            value = _share_excluded([row["status"] in ("excluded", sobol_fits.ERROR) for row in fits if (
                row["family"], row["cell"], int(row["n"])) == (family, cell, CHECK_N)])
            expected = _share_excluded([float(row["excluded"]) == 1 for row in stored if (
                row["family"], row["method"], int(row["t"])) == (family, cell, CHECK_T)])
            missing = ("no fits at n = 200, so not judged; " if math.isnan(value) else
                       "no stored fits in sampler_per_fit.csv, so not judged; " if math.isnan(expected) else
                       "a subset was asked for, so not judged; " if subset else "")
            checks.append(tier_a._check(
                "excluded_share_matches_stored_runs", f"{family}/{cell}",
                "" if math.isnan(value) else value, "" if math.isnan(expected) else expected, SHARE_TOLERANCE,
                None if missing else tier_a._within(value, expected, SHARE_TOLERANCE),
                f"{missing}share of excluded fits at n = 200 against the stored runs' at t = 199, whose points "
                "the acquisition chose; a fit that raised counts as excluded; ten fits give a share in steps of 0.1"))
    return checks


def run(fits_root: Path, out: Path, subset: bool = False) -> None:
    common.guard_out(out, fits_root)
    fit_dirs = [sobol_fits.seed_dir(fits_root, family, cell, seed) for family in sobol_fits.FAMILIES
                for cell in common.CELL_DIRS for seed in sobol_fits.SEEDS]
    found = [(fit_dir, row) for fit_dir in fit_dirs for row in sobol_fits.read_fits(fit_dir).values()]
    if not found:
        raise FileNotFoundError(f"no fit under {fits_root}: run sobol_fits.py first")
    profiles, flat, readouts = [], [], []
    for fit_dir, row in found:
        of_fit, of_roles = fit_profiles(fit_dir, row)
        profiles += of_fit
        flat += of_roles
        print(f"{row['family']}/{row['cell']}/seed{int(row['seed']):02d} n={row['n']}: profiled", flush=True)
    for fit_dir in dict.fromkeys(fit_dir for fit_dir, _ in found):
        readouts += lengthscale_vs_n_rows(fit_dir)
    folder = Path(out) / "tables"
    stored = folder / "sampler_per_fit.csv"
    tables = {
        "lengthscale_vs_n": summarize(readouts, ("n", "group", "site"), READOUTS),
        "profile": profiles,
        "profile_flatness": flat,
        "profile_flatness_summary": summarize(flat, ("n", "role"), RANGES),
        "crosschecks_sobol_fits": crosscheck_rows(
            [row for fit_dir in fit_dirs for row in sobol_fits.read_rows(fit_dir).values()],
            tier_a._read_table(stored) if stored.exists() else [], subset),
        "notes_sobol_fits": [{"table": name, "note": note} for name, note in NOTES.items()],
    }
    for name, rows in tables.items():
        tier_a.write_table(folder / f"{name}.csv", rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exploratory readouts of the fits on Sobol designs.")
    parser.add_argument("--fits", type=Path, required=True, help="the root that sobol_fits.py wrote")
    parser.add_argument("--out", type=Path, required=True, help="the output directory, not inside --fits")
    parser.add_argument("--subset", action="store_true",
                        help="not all fits were asked for: leave the cross-checks unjudged")
    args = parser.parse_args(argv)
    run(args.fits, args.out, subset=args.subset)
    return 0


if __name__ == "__main__":
    sys.exit(main())
