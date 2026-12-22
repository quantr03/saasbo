"""The kernel matrix and the hyperparameter gradient as the dimension grows (exploratory, analysis C1).

    python kernel_dim.py rows  --out O --cell C [--smoke]
    python kernel_dim.py merge --out O

`rows` computes one cell, a directory name of `common.CELL_DIRS`, and writes
`O/parts_kernel_dim/kernel_dim__<C>.csv`, apart from the parts of `tier_a.py`, which reads all of `O/parts/`.
`merge` writes `O/tables/kernel_dim`, `kernel_dim_by_D`, `crosschecks_kernel_dim` and `notes_kernel_dim`
from the parts that exist. No stored run is read: the designs and objectives are built here. The analysis is
exploratory, outside the preregistered SQ1 to SQ3.

For each D of `DIMS`, n of `NS` and repetition, X is the loop's own scrambled Sobol design and z the
standardized noisy values of the objective `aligned3` there. On these data every cell is evaluated, with its
own kernel and model, under three settings of its hyperparameters:

- `dense`: every coordinate has lengthscale `ell0`, one of `ELL0`, and the same relevance;
- `sparse`: the first `S_ACTIVE` coordinates as in `dense`, and the relevance of the rest is 1e-4 of theirs.
  They are not the coordinates the objective depends on, and no fit has chosen them;
- `prior`: `N_DRAWS` draws of the cell's prior. They are prior draws, conditioned on no data.

The parameters of `dense` and `sparse`, where w_j is 1 on the coordinates that are relevant and 1e-4 on the
rest, and W is the sum of w_j. In all cells `mean` is 0, `noise` 1e-2 and the local scale w_j.

| cell | kernel_tausq | relevance | lengthscale | outputscale | mean diagonal |
|---|---|---|---|---|---|
| additive-amplitude | 1 / W | a_sq = w_j / W | kernel_ell = ell0 | none | 1 |
| product-amplitude | 1 / W | a_sq = w_j / W | kernel_ell = ell0 | none | prod(1 + a_sq) |
| additive-lengthscale | ell0^-2 | rho_j = w_j ell0^-2 | rho_j^-0.5 | 1 / sum_j v(rho_j^-0.5) | 1 |
| product-lengthscale | ell0^-2 | rho_j = w_j ell0^-2 | rho_j^-0.5 | 1 | 1 |

The mean diagonal is the one over [0,1]^D. Only that of product-lengthscale is constant in x. In `dense` the
two additive cells have the same kernel and differ in their gradients alone. The kernel of
product-amplitude is a product of 1 + a_sq_j kbar_j without a scale of its own, so its diagonal cannot be 1:
it takes the amplitudes of additive-amplitude, which gives a mean between 2.48 and e at any D. In these two
settings its constant term also keeps its off-diagonal entries away from 0. In a prior draw at large D the
product over the diagonal can be so large that the constant no longer counts.

Two gradients are taken in the unconstrained coordinates, the logarithm of every site but `mean`.
`grad_lik_*` is that of the likelihood's part of the potential alone, the negative log marginal likelihood:
whether it vanishes as D grows is the question of Papenmeier et al. (2025), Figure 1. `grad_*` is that of the
whole potential, the negative log joint density that NUTS uses, and so includes the prior, which does not
vanish: its part is log(ell0) / 1.5^2 for `kernel_ell` at any D, and for a local scale 0 on the relevant
coordinates, whose scale is 1 for that reason, and -1 on the others of `sparse`. `noise` is the site's value;
BoTorch adds 1e-4 to it in the density, and the information gain takes it as `infogain.py` does.

The design is part of the result where D exceeds n: the coordinates of the first points of a Sobol sequence
are then correlated. With 100 points at D = 1000 and ell0 = 0.5, the off-diagonal sd of the additive cells in
`dense` is 0.066 of the mean diagonal, against 0.024 on independent uniform points.
"""
from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch
from numpyro.infer.util import compute_log_probs, constrain_fn, potential_energy, unconstrain_fn

HERE = Path(__file__).resolve().parent
for path in (str(HERE), str(HERE.parents[1])):
    if path not in sys.path:
        sys.path.insert(0, path)

import common  # noqa: E402
import infogain  # noqa: E402
import tier_a  # noqa: E402
from prior_draws import prior_draws  # noqa: E402
from sagp.bo import initial_design  # noqa: E402
from sagp.gp import (  # noqa: E402
    CELLS, MIN_INFERRED_NOISE_LEVEL, CellGP, CellKey, standardize, v_of_ell)
from synthobj.families import make_family, noise_rng  # noqa: E402

DIMS = (10, 20, 50, 100, 200, 500, 1000)
NS = (20, 100)
ELL0 = (0.05, 0.1, 0.28, 0.5, 1.0, 2.0)
REPS = 10
S_ACTIVE = 5
N_DRAWS = 16  # as many as a stored fit keeps
IRRELEVANT = 1e-4  # the relevance of the other coordinates in `sparse`, over that of the first S_ACTIVE
NOISE = 1e-2
SMOKE_DIMS, SMOKE_REPS = (10, 100), 1

PARTS = "parts_kernel_dim"
KEYS = ("cell", "D", "n", "rep", "setting", "ell0", "draw")
OFFDIAG, SHARE = "offdiag_sd_over_mean_diag", "share_offdiag_below_1e-8"
_DETERMINISTIC = {"a_sq", "kernel_inv_length_sq", "lengthscale"}  # the other sites are sampled

_SETTINGS = ("dense, sparse and prior are settings of the hyperparameters, not fits: the prior rows are "
             "prior draws, conditioned on no data.")
_GRADIENT = ("The columns grad_lik_* are the gradient of the negative log marginal likelihood alone; its "
             "values below about 1e-30 are not accurate, and a 0 means no more than that. The lengthscale site "
             "is kernel_ell for the amplitude cells, and _kernel_inv_length_sq for the lengthscale cells: half the "
             "gradient in the log lengthscale, with the opposite sign. The "
             "columns grad_abs_mean__* and grad_share_below_1e-12__* are that of the whole potential NUTS uses, "
             "which includes the prior and so does not vanish where the data say nothing: the prior's part at "
             "any D is log(ell0) / 1.5^2 for kernel_ell and, for a local scale, 0 on the relevant and -1 on the "
             "other coordinates.")
NOTES = {
    "kernel_dim": "Exploratory. The kernel matrix of each cell and the gradient of its potential against the "
                  f"dimension, computed offline, one row per setting. {_SETTINGS} draw = median is the median "
                  f"over the draws for which a quantity is finite. {_GRADIENT}",
    "kernel_dim_by_D": "Exploratory. The table kernel_dim over the repetitions, which are the unit: ten "
                       "objectives and designs per D. The prior rows summarize each repetition's median over "
                       f"its draws. {_SETTINGS} {_GRADIENT} Where D exceeds n the coordinates of a Sobol design "
                       "are correlated, which keeps the additive kernels in the dense setting further from "
                       "diagonal than on independent points.",
    "crosschecks_kernel_dim": "Checks of the exploratory table kernel_dim_by_D against numbers known in "
                              "advance; passed is empty where a check does not apply or is not one of pass "
                              "or fail.",
}


def cell_name(cell_key: CellKey) -> str:
    return "-".join(cell_key)


# --- the data and the settings ---


def dataset(D: int, n: int, rep: int) -> tuple[np.ndarray, np.ndarray]:
    """X (n, D) and the standardized noisy values z (n,): what `sagp.bo.run_bo` would fit if its initial
    design had n points. At D = 100 and n = 20 these are the data of the stored fits at t = 20."""
    objective = make_family("aligned3", rep, D=D)
    X = initial_design(D, n, rep)
    y = np.array([objective.observe(X[t:t + 1], noise_rng(rep, run=t))[0] for t in range(n)])
    return X, standardize(y)[0]


def setting_params(cell_key: CellKey, D: int, ell0: float, n_active: int) -> dict[str, np.ndarray]:
    """The cell's sites with the first `n_active` coordinates relevant at lengthscale `ell0`: `dense` for
    `n_active` = D and `sparse` for `S_ACTIVE`. The values are those of the module's table."""
    local = np.where(np.arange(D) < n_active, 1.0, IRRELEVANT)
    params = {"mean": 0.0, "noise": NOISE}
    if cell_key[1] == "amplitude":
        tausq = 1.0 / local.sum()
        params |= {"kernel_tausq": tausq, "_a_sq": local, "a_sq": tausq * local,
                   "kernel_ell": np.full(D, ell0)}
    else:
        tausq = ell0**-2.0
        rho = tausq * local
        scale = 1.0 if cell_key[0] == "product" else 1.0 / float(v_of_ell(rho**-0.5).sum())
        params |= {"outputscale": scale, "kernel_tausq": tausq, "_kernel_inv_length_sq": local,
                   "kernel_inv_length_sq": rho}
    return {site: np.asarray(value) for site, value in params.items()}


# --- the readouts ---


def offdiag_stats(K: np.ndarray, noise: float) -> dict[str, float]:
    """How far the kernel matrix K (n, n) is from a diagonal one.

    The off-diagonal entries' standard deviation, mean and share of absolute values below 1e-8 are all
    relative to the mean of the diagonal. `ig`, `ceiling` and their `ratio` are those of
    `infogain.info_gain`, NaN if I + K / noise has no factorization in floating point. All are NaN if K
    overflows, as the product of a prior draw's many amplitudes can.
    """
    stats = dict.fromkeys((OFFDIAG, "offdiag_mean_over_mean_diag", SHARE, "ig", "ceiling", "ratio",
                           "diag_mean"), math.nan)
    if not np.isfinite(np.abs(K).sum()):
        return stats
    diag_mean = float(np.diag(K).mean())
    scaled = K / diag_mean  # before the squares of the standard deviation, which could overflow
    offdiag = scaled[~np.eye(len(K), dtype=bool)]
    stats |= {OFFDIAG: infogain.offdiag_sd_over_mean_diag(scaled),
              "offdiag_mean_over_mean_diag": float(offdiag.mean()),
              SHARE: float((np.abs(offdiag) < 1e-8).mean()), "diag_mean": diag_mean}
    try:
        ig, ceiling = infogain.info_gain(K, noise)
    except np.linalg.LinAlgError:
        return stats
    if math.isfinite(ig) and math.isfinite(ceiling):
        stats |= {"ig": ig, "ceiling": ceiling, "ratio": ig / ceiling}
    return stats


def cell_model(cell_key: CellKey, X: np.ndarray, z: np.ndarray) -> tuple[Callable[[], None], list[str]]:
    """The NumPyro model that NUTS samples for the cell on X (n, D) and z (n,), and its sampled sites."""
    cell = CELLS[cell_key]
    model = CellGP(torch.as_tensor(X), torch.as_tensor(z)[:, None], cell=cell).pyro_model.sample
    return model, [site for site in cell.sites if site not in _DETERMINISTIC]


def _grads_at(
    cell_key: CellKey, X: np.ndarray, z: np.ndarray
) -> Callable[[dict[str, np.ndarray]], tuple[dict[str, np.ndarray], dict[str, np.ndarray]]]:
    """`potential_grad` and `likelihood_grad` on fixed data, compiled once for all parameters."""
    model, sampled = cell_model(cell_key, X, z)

    def potential(free):
        return potential_energy(model, (), {}, free)

    def likelihood(free):
        return -compute_log_probs(model, (), {}, constrain_fn(model, (), {}, free))[0]["Y"]

    @jax.jit
    def grads(params):
        free = unconstrain_fn(model, (), {}, params)
        return jax.grad(potential)(free), jax.grad(likelihood)(free)

    def grads_of(params: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        values = {site: jnp.asarray(params[site], dtype=jnp.float64) for site in sampled}
        full, of_likelihood = grads(values)
        return ({site: np.asarray(value) for site, value in full.items()},
                {site: np.asarray(value) for site, value in of_likelihood.items()})
    return grads_of


def potential_grad(
    cell_key: CellKey, X: np.ndarray, z: np.ndarray, params: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """The gradient, per sampled site, of the potential NUTS uses for the cell on X (n, D) and z (n,).

    The potential is NumPyro's: the negative log joint density of the cell's model, the Jacobian of the
    transforms included, in the unconstrained coordinates. `params` holds the sites' own, constrained
    values; deterministic sites in it are ignored.
    """
    return _grads_at(cell_key, X, z)(params)[0]


def likelihood_grad(
    cell_key: CellKey, X: np.ndarray, z: np.ndarray, params: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """The part of `potential_grad` that comes from the data: the gradient of the negative log marginal
    likelihood, NumPyro's log density of the observed site alone, in the same coordinates.

    It is differentiated by itself, and not taken as a difference, so that values far below the rounding
    error of the prior's part survive. They do so down to about 1e-30: below that, the compiled derivative
    of the product-lengthscale kernel loses the off-diagonal terms beside the diagonal's and can return 0.
    """
    return _grads_at(cell_key, X, z)(params)[1]


def grad_summary(grad: dict[str, np.ndarray], kind: str) -> dict[str, float]:
    """Per site, the mean absolute component and the share of them below 1e-12, NaN if any is not finite,
    in columns that begin with `kind`."""
    summary = {}
    for site, values in grad.items():
        size, finite = np.abs(values), np.isfinite(values).all()
        summary[f"{kind}_abs_mean__{site}"] = float(size.mean()) if finite else math.nan
        summary[f"{kind}_share_below_1e-12__{site}"] = float((size < 1e-12).mean()) if finite else math.nan
    return summary


def _finite_median(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(np.median(finite)) if finite else math.nan


def kernel_dim_rows(cell_key: CellKey, D: int, n: int, rep: int) -> list[dict]:
    """One row per setting: `dense` and `sparse` at each `ELL0`, each prior draw, and the median over the
    draws (`draw` = median) of every quantity, over the draws for which it is finite."""
    X, z = dataset(D, n, rep)
    grads_of = _grads_at(cell_key, X, z)
    settings = [(name, ell0, "", {site: value[None] for site, value in
                                  setting_params(cell_key, D, ell0, n_active).items()}, 0)
                for name, n_active in (("dense", D), ("sparse", S_ACTIVE)) for ell0 in ELL0]
    draws = prior_draws(cell_key, D, N_DRAWS, seed=rep)
    settings += [("prior", "", s, draws, s) for s in range(N_DRAWS)]
    rows = []
    for name, ell0, draw, params, s in settings:
        K = infogain.kernel_matrix(cell_name(cell_key), X, params, s, None)
        noise = max(float(params["noise"][s]), MIN_INFERRED_NOISE_LEVEL)
        full, likelihood = grads_of({site: values[s] for site, values in params.items()})
        rows.append({**dict(zip(KEYS, (cell_name(cell_key), D, n, rep, name, ell0, draw))),
                     **offdiag_stats(K, noise), **grad_summary(full, "grad"),
                     **grad_summary(likelihood, "grad_lik")})
    of_draws = rows[-N_DRAWS:]
    return [*rows, {column: "median" if column == "draw" else value if column in KEYS
                    else _finite_median([row[column] for row in of_draws])
                    for column, value in of_draws[0].items()}]


def run_rows(out: Path, cell: str, *, smoke: bool = False) -> None:
    dims, reps = (SMOKE_DIMS, SMOKE_REPS) if smoke else (DIMS, REPS)
    rows = []
    for D in dims:
        for n in NS:
            for rep in range(reps):
                rows += kernel_dim_rows(tuple(cell.split("-")), D, n, rep)
                print(f"kernel_dim: {cell} D={D} n={n} rep={rep} done", flush=True)
    tier_a.write_table(Path(out) / PARTS / f"kernel_dim__{cell}.csv", rows)


# --- merge ---


def by_dimension(rows: list[dict]) -> list[dict]:
    """One cell's rows over the repetitions: the median and its interval, for each quantity.

    Of the prior rows only each repetition's median over the draws is read. NaN values are left out, and
    `n_reps` counts the others.
    """
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        if row["setting"] != "prior" or row["draw"] == "median":
            groups.setdefault(tuple(row[c] for c in ("cell", "D", "n", "setting", "ell0")), []).append(row)
    table = []
    for key, group in groups.items():
        for quantity in (column for column in group[0] if column not in KEYS):
            values = [row[quantity] for row in group if math.isfinite(row[quantity])]
            if values:
                median, low, high = common.seed_interval(np.array(values))
                table.append({**dict(zip(("cell", "D", "n", "setting", "ell0"), key)), "quantity": quantity,
                              "median": median, "low": low, "high": high, "n_reps": len(values)})
    return table


def _median(table: list[dict], quantity: str, **where) -> float | None:
    """The median in the row of `kernel_dim_by_D` that matches; None if there is none."""
    return next((row["median"] for row in table if row["quantity"] == quantity
                 and all(row[column] == value for column, value in where.items())), None)


def stored_range_checks(table: list[dict], stored: list[dict[str, str]]) -> list[dict]:
    """Per cell, the prior draws' off-diagonal statistic beside the stored fits' at t = 20. Never judged."""
    note = ("exploratory and informational, not an identity, so not judged: the stored fits are conditioned on "
            "data and the prior draws are not")
    checks = []
    for cell in common.CELL_DIRS:
        value = _median(table, OFFDIAG, cell=cell, D=100, n=20, setting="prior")
        fits = [float(row[OFFDIAG]) for row in stored if (row["method"], row["t"]) == (cell, "20")]
        checks.append(tier_a._check(
            "prior_offdiag_within_stored_range", f"{cell}/D100/n20", "" if value is None else value,
            f"{min(fits):.4g} to {max(fits):.4g}" if fits else "", "",
            None, f"{note}; " + (
                f"expected is the range of the {len(fits)} stored fits at t = 20, all families" if fits
                else "no stored fits in infogain_per_fit.csv")))
    return checks


def known_value_checks(table: list[dict]) -> list[dict]:
    """The collapse of the product kernel and the flat ratio of the additive one, both at n = 100."""
    def absent(D: int) -> str:
        return f"; no D = {D} in this output, so not judged (a smoke run has D = 10 and 100 only)"

    value = _median(table, SHARE, cell="product-lengthscale", D=1000, n=100, setting="dense", ell0=0.1)
    checks = [tier_a._check(
        "dense_collapse", "product-lengthscale/dense/ell0=0.1/D1000/n100", "" if value is None else value,
        "above 0.99", "", None if value is None else value > 0.99,
        "share of off-diagonal entries below 1e-8 of the mean diagonal"
        + (absent(1000) if value is None else ""))]
    for D in (10, 1000):
        value = _median(table, OFFDIAG, cell="additive-amplitude", D=D, n=100, setting="sparse", ell0=0.5)
        checks.append(tier_a._check(
            "additive_ratio_flat_in_D", f"additive-amplitude/sparse/ell0=0.5/D{D}/n100",
            "" if value is None else value, 0.346, 0.03,
            None if value is None else tier_a._within(value, 0.346, 0.03),
            "off-diagonal sd over mean diagonal against sqrt(0.60 / 5)" + (absent(D) if value is None else "")))
    return checks


def finite_check(cell: str, rows: list[dict]) -> dict:
    """How many prior draws have a quantity that is not finite, and so is left out of the medians."""
    draws = [row for row in rows if row["setting"] == "prior" and row["draw"] != "median"]
    lost = Counter(row["D"] for row in draws if not all(
        math.isfinite(value) for column, value in row.items() if column not in KEYS))
    where = ", ".join(f"{count} at D = {D}" for D, count in sorted(lost.items()))
    return tier_a._check(
        "prior_draws_not_finite", cell, sum(lost.values()), "", "", None,
        f"of {len(draws)} prior draws{f' ({where})' if where else ''}; the kernel matrix overflows or has no "
        "factorization in floating point, and the draw is left out of the medians of the quantities concerned")


def run_merge(out: Path) -> None:
    folder = Path(out) / "tables"
    parts = {cell: [tier_a._typed(row) for row in tier_a._read_table(path)] for cell in common.CELL_DIRS
             if (path := Path(out) / PARTS / f"kernel_dim__{cell}.csv").exists()}
    if not parts:
        raise FileNotFoundError(f"no kernel_dim parts in {out}/{PARTS}: run `rows` first")
    table = [row for rows in parts.values() for row in by_dimension(rows)]
    fits = folder / "infogain_per_fit.csv"
    tables = {
        "kernel_dim": [row for rows in parts.values() for row in rows],
        "kernel_dim_by_D": table,
        "crosschecks_kernel_dim": [
            *stored_range_checks(table, tier_a._read_table(fits) if fits.exists() else []),
            *known_value_checks(table),
            *(finite_check(cell, rows) for cell, rows in parts.items())],
        "notes_kernel_dim": [{"table": name, "note": note} for name, note in NOTES.items()],
    }
    for name, rows in tables.items():
        tier_a.write_table(folder / f"{name}.csv", rows)
    if missing := [cell for cell in common.CELL_DIRS if cell not in parts]:
        print(f"no part of {', '.join(missing)}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The exploratory kernel-against-dimension computation.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("rows", "merge"):
        command = commands.add_parser(name)
        command.add_argument("--out", type=Path, required=True, help="the output directory")
        if name == "rows":
            command.add_argument("--cell", choices=common.CELL_DIRS, required=True)
            command.add_argument("--smoke", action="store_true",
                                 help="D of 10 and 100, n of 20 and 100, one repetition")
    args = parser.parse_args(argv)
    if args.command == "rows":
        run_rows(args.out, args.cell, smoke=args.smoke)
    else:
        run_merge(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
