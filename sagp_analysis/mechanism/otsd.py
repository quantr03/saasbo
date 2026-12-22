"""Exploration, as the observation traveling salesman distance (exploratory, analysis A2).

The observation traveling salesman distance (OTSD) of Papenmeier et al., "Exploring Exploration in
Bayesian Optimization" (UAI 2025), is the length of a closed tour over the points evaluated so far,
built by inserting each point, in observation order, where it lengthens the tour least. It covers every
evaluated point, the initial design included. `otsd_rows` computes it for one run in the full space and
in projections onto groups of coordinates, and `summarize` reduces the rows of many runs to a median
and interval over seeds, beside the paired ratio to the `sobol` run of the same seed.
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np

import common

QUANTITIES = ("otsd", "otsd_norm", "nn_step", "ratio_to_sobol")  # what `summarize` reduces


def otsd_path(X: np.ndarray) -> np.ndarray:
    """The OTSD after each of the points `X` (T, d), by Algorithm 1 of the paper.

    Element k is the value of the first k + 1 points, so element 0 is 0. Ties between insertion
    positions go to the first along the tour, which starts at the first point.
    """
    distance = np.stack([np.linalg.norm(X - x, axis=1) for x in X])
    tour = np.array([0])
    added = np.zeros(len(X))
    for k in range(1, len(X)):
        after = np.roll(tour, -1)  # the successor of each point; the last one's is the first point
        cost = distance[tour, k] + distance[k, after] - distance[tour, after]
        i = int(np.argmin(cost))
        added[k] = cost[i]
        tour = np.insert(tour, i + 1, k)
    return np.cumsum(added)


def psi(d: int, t: np.ndarray) -> np.ndarray:
    """The paper's normalization of the OTSD of `t` points in [0, 1]^d (its Eq. 2), for d >= 3."""
    if d < 3:
        raise ValueError(f"the normalization of the OTSD is stated for d >= 3, not d = {d}")
    return 2.0 * np.sqrt(5.0 * d) * (1.5 * np.asarray(t)) ** (1.0 - 1.0 / d)


def nn_step(X: np.ndarray) -> np.ndarray:
    """The distance from each point to the nearest earlier one, over sqrt(d); NaN for the first."""
    steps = [np.linalg.norm(X[:t] - X[t], axis=1).min() for t in range(1, len(X))]
    return np.array([np.nan, *steps]) / np.sqrt(X.shape[1])


def otsd_rows(run: common.Run, groups: dict[str, np.ndarray]) -> list[dict]:
    """One row per space and t = 0 .. T-1: `otsd`, `otsd_norm` and `nn_step` of the points up to t.

    The spaces are `full` and one per key of `groups`, a mask (D,) that selects the columns of X; a
    mask that selects none has no rows. A mask is fixed along the tour, so a split that changes with
    the iteration must be given as it stands at one iteration. `otsd_norm` is `otsd` over
    `psi(d, t + 1)`, and NaN at t = 0 and in a space with d < 3.
    """
    T = len(run.X)
    rows = []
    for space, mask in {"full": np.ones(run.D, dtype=bool), **groups}.items():
        X = run.X[:, mask]
        d = X.shape[1]
        if d == 0:
            continue
        otsd, step = otsd_path(X), nn_step(X)
        norm = np.full(T, np.nan)
        if d >= 3:
            norm[1:] = otsd[1:] / psi(d, np.arange(2, T + 1))
        rows += [{"family": run.family, "method": run.method, "seed": run.seed, "t": t,
                  "space": space, "d": d, "otsd": float(otsd[t]), "otsd_norm": float(norm[t]),
                  "nn_step": float(step[t])} for t in range(T)]
    return rows


def summarize(
    rows: list[dict], sobol_rows: list[dict], ts: Iterable[int] | None = None
) -> list[dict]:
    """The rows of `otsd_rows`, reduced to one row per (family, method, space, t) and quantity.

    `ratio_to_sobol` is `otsd` over that of the `sobol_rows` row of the same family, seed, space and
    t, and undefined where that is 0 or absent. `median`, `low` and `high` are `common.seed_interval`
    over the seeds where the quantity is defined, which `n_seeds` counts; a quantity defined for no
    seed has no row. Only the iterations `ts` are kept, by default every fifth and the last. The
    grouping is fixed and holds `family` and `method`, so runs of different ones are never pooled.

    A space whose mask differs between methods, such as `model_active`, has a ratio only if the
    `sobol` run was projected with the same mask, so it needs one call per method, each with its own
    `sobol_rows`. `ValueError` if `sobol_rows` holds more than one value for a cell.
    """
    sobol: dict[tuple, float] = {}
    for row in sobol_rows:
        key = (row["family"], row["seed"], row["space"], row["t"])
        if key in sobol:
            raise ValueError(f"sobol_rows holds more than one row for {key}")
        sobol[key] = row["otsd"]
    if ts is None:
        observed = {row["t"] for row in rows}
        ts = {t for t in observed if t % 5 == 0 or t == max(observed)}
    kept = set(ts)

    cells: dict[tuple, dict[str, list[float]]] = {}
    for row in rows:
        if row["t"] not in kept:
            continue
        reference = sobol.get((row["family"], row["seed"], row["space"], row["t"]), 0.0)
        ratio = row["otsd"] / reference if reference > 0 else np.nan
        cell = cells.setdefault((row["family"], row["method"], row["space"], row["t"]),
                                {quantity: [] for quantity in QUANTITIES})
        for quantity, values in cell.items():
            values.append(ratio if quantity == "ratio_to_sobol" else row[quantity])

    table = []
    for (family, method, space, t), cell in cells.items():
        for quantity, values in cell.items():
            defined = np.array([v for v in values if not np.isnan(v)])
            if len(defined) == 0:
                continue
            median, low, high = common.seed_interval(defined)
            table.append({"family": family, "method": method, "space": space, "t": t,
                          "quantity": quantity, "median": median, "low": low, "high": high,
                          "n_seeds": len(defined)})
    return table
