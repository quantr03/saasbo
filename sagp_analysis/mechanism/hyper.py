"""Hyperparameter trajectories, and how far the draws moved from the prior (exploratory, analysis A4).

Both readouts describe the draws the BO loop used. No fit of the amplitude cells passed the
convergence check, and fewer than half of those of the lengthscale cells did, so the draws are not
called a posterior and every row says whether its fits passed. `trajectory_rows` follows each site
over the iterations; `contraction_rows` compares the draws of a group of coordinates with draws from
the prior, which `prior_draws.py` makes and the caller passes in, so that this module needs no model
code.

`groups` maps a name to a boolean mask, as `common.coordinate_groups` returns it. A mask is (D,), or
(T, D) for a split that changes with the iteration, such as the model's own active set; a group that
is empty at some t takes nothing from the fit at t.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Iterator

import numpy as np
from scipy.stats import ks_2samp

import common

# Standard deviation of the natural log of a site under its prior: LogNormal(0, 1.5) on the amplitude
# cells' lengthscales, half-Cauchy(1) on the local scales of all four cells.
PRIOR_LOG_SD = {"kernel_ell": 1.5, "_a_sq": math.pi / 2, "_kernel_inv_length_sq": math.pi / 2}
VECTOR_SITES = ("a_sq", "_a_sq", "kernel_ell",
                "kernel_inv_length_sq", "_kernel_inv_length_sq", "lengthscale")  # (draws, coordinates)
SCALAR_SITES = ("kernel_tausq", "noise", "outputscale")  # (draws,)
HALF_WINDOW = 2  # a grid point t pools the fits t-2 .. t+2


def _identity(run: common.Run, t: int) -> dict:
    return {"family": run.family, "method": run.method, "seed": run.seed, "t": t}


def _status(run: common.Run, t: int) -> str:
    return run.rows[t - run.n_init]["status"]


def _members(run: common.Run, mask: np.ndarray, t: int) -> np.ndarray:
    return np.broadcast_to(mask, run.X.shape)[t]


def _by_group(
    run: common.Run, groups: dict[str, np.ndarray], t: int, values: np.ndarray
) -> Iterator[tuple[str, np.ndarray]]:
    """The groups that are not empty at `t`, each with its columns of `values` (draws, coordinates).

    `oracle_S` stores the columns of S alone: all of them are then `active`, and no other group is
    defined. Its rows appear only if the caller passes a group named `active`, whose mask is not used.
    """
    n_columns = values.shape[1]
    if n_columns != run.D:
        if n_columns != len(run.S):
            raise ValueError(f"{run.dir}: {n_columns} columns at t = {t}, neither D nor |S|")
        if "active" in groups:
            yield "active", values
        return
    for name, mask in groups.items():
        members = _members(run, mask, t)
        if members.any():
            yield name, values[:, members]


def trajectory_rows(run: common.Run, groups: dict[str, np.ndarray]) -> list[dict]:
    """Per iteration, the median and quartiles of log10 of each site the draws hold.

    A site of `VECTOR_SITES` has one row per group, over the group's coordinates and the draws
    together; one of `SCALAR_SITES` has one row, over the draws, with `group` empty. `status` is the
    iteration's. An iteration without a sample file has no rows.
    """
    rows = []
    for t in range(run.n_init, len(run.X)):
        draws = common.load_draws(run, t)
        if draws is None:
            continue
        pools = [(name, site, values) for site in VECTOR_SITES if site in draws
                 for name, values in _by_group(run, groups, t, draws[site])]
        pools += [("", site, draws[site]) for site in SCALAR_SITES if site in draws]
        for name, site, values in pools:
            q25, median, q75 = np.quantile(np.log10(values), [0.25, 0.5, 0.75])
            rows.append({**_identity(run, t), "group": name, "site": site, "median": float(median),
                         "q25": float(q25), "q75": float(q75), "n_values": values.size,
                         "status": _status(run, t)})
    return rows


def pooled_stats(log_draws: np.ndarray, log_prior: np.ndarray) -> dict[str, float]:
    """How the pooled log draws (n,) of a site differ from the logs (m,) of draws from its prior.

    `var_ratio` is the ratio of their (unbiased) variances and `contraction` 1 minus it: near 0 where
    the data say nothing, near 1 where they pin the parameter down, and negative where the draws
    spread more than the prior. `ks` is the two-sample Kolmogorov-Smirnov distance and `shift` the
    difference of the medians, draws minus prior.
    """
    var_ratio = float(np.var(log_draws, ddof=1) / np.var(log_prior, ddof=1))
    # Only the distance is used. The method concerns the p-value, whose exact form is slow.
    ks = ks_2samp(log_draws, log_prior, method="asymp").statistic
    return {"var_ratio": var_ratio, "contraction": 1.0 - var_ratio, "ks": float(ks),
            "shift": float(np.median(log_draws) - np.median(log_prior))}


def _within_sd(fits: list[np.ndarray]) -> float:
    """The median over fits and coordinates of the sd over one fit's draws; NaN for single draws."""
    if any(len(values) < 2 for values in fits):
        return math.nan
    return float(np.median(np.concatenate([values.std(axis=0, ddof=1) for values in fits])))


def contraction_rows(
    run: common.Run, groups: dict[str, np.ndarray], prior: dict[str, np.ndarray],
    ts: Iterable[int] | None = None, only_ok: bool = False,
) -> list[dict]:
    """Per grid point, group and site of `PRIOR_LOG_SD`, the draws against `prior`, on the log scale.

    `prior` maps a site to an array of draws from its prior, of any shape. A grid point t of `ts`
    (by default `common.T_GRID`) within the run's BO rows pools the fits t-2 .. t+2 that exist,
    their draws and the group's coordinates, because one fit keeps 16 draws. The columns are those
    of `pooled_stats`, and `within_sd`, the median over fits and coordinates of the standard
    deviation over one fit's draws: it is small for a chain that is stuck, which the pooled columns alone
    do not show. NUTS starts uniformly on (-2, 2) in the log of these sites, so chains that never left
    their starting values pool to that distribution and not to the prior: for `kernel_ell`, whose prior has
    a standard deviation of 1.5, a contraction of about 0.39 without any data. `n_fits` counts the
    fits that gave values and `share_fits_ok` is the share of them that passed the convergence
    check. With `only_ok`, only the fits of iterations whose status is `ok` are pooled, so that share
    is 1, and a window without one has no row.

    The local scales `_a_sq` and `_kernel_inv_length_sq` are to be read only on groups that were not
    defined from the same draws, such as the true split. `model_active` and `model_inactive` threshold
    these draws, so there the contraction and shift of a local scale measure the selection, and are
    far from 0 even without data. For such groups the caller passes a `prior` that holds `kernel_ell`
    alone, which the prior makes independent of the amplitude.
    """
    log_prior = {site: np.log(prior[site]).ravel() for site in PRIOR_LOG_SD if site in prior}
    last = len(run.X) - 1
    rows = []
    for t in common.T_GRID if ts is None else ts:
        if not run.n_init <= t <= last:
            continue
        pools: dict[tuple[str, str], list[np.ndarray]] = {}
        passed: dict[tuple[str, str], list[bool]] = {}
        for s in range(max(run.n_init, t - HALF_WINDOW), min(last, t + HALF_WINDOW) + 1):
            if only_ok and _status(run, s) != "ok":
                continue
            draws = common.load_draws(run, s) or {}
            for site in log_prior.keys() & draws.keys():
                for name, values in _by_group(run, groups, s, np.log(draws[site])):
                    pools.setdefault((name, site), []).append(values)
                    passed.setdefault((name, site), []).append(_status(run, s) == "ok")
        for name in groups:
            for site in log_prior:
                if (name, site) not in pools:
                    continue
                fits = pools[name, site]
                pooled = np.concatenate([values.ravel() for values in fits])
                rows.append({**_identity(run, t), "group": name, "site": site,
                             **pooled_stats(pooled, log_prior[site]), "within_sd": _within_sd(fits),
                             "n_values": len(pooled), "n_fits": len(fits),
                             "share_fits_ok": float(np.mean(passed[name, site]))})
    return rows


def summarize(rows: list[dict], by: tuple[str, ...], quantities: tuple[str, ...]) -> list[dict]:
    """The rows of either readout, reduced over seeds to one row per cell of `by` and quantity.

    A run gives one number per cell, the mean of its values there (a single one if `by` holds every
    other key of the rows). `median`, `low` and `high` are `common.seed_interval` over those numbers
    and `n_seeds` counts them. NaN values are left out, and so is a cell without any other value.
    `ValueError` unless `by` holds `family` and `method`: runs of different ones that share a seed
    would count as one.
    """
    if not {"family", "method"} <= set(by):
        raise ValueError(f"`by` must hold family and method, as the unit is a seed of one: {by}")
    cells: dict[tuple, dict[int, list[float]]] = {}
    for row in rows:
        key = tuple(row[column] for column in by)
        for quantity in quantities:
            if not math.isnan(row[quantity]):
                by_seed = cells.setdefault((*key, quantity), {})
                by_seed.setdefault(row["seed"], []).append(row[quantity])
    table = []
    for (*key, quantity), by_seed in cells.items():
        per_seed = np.array([np.mean(values) for values in by_seed.values()])
        median, low, high = common.seed_interval(per_seed)
        table.append({**dict(zip(by, key)), "quantity": quantity, "median": median, "low": low,
                      "high": high, "n_seeds": len(per_seed)})
    return table
