"""Health of the NUTS sampler over the stored fits (exploratory, analyses A3 and A5).

`sampler_rows` reads one run's sampler columns from `iterations.csv`, `sampler_summary` reduces the
rows of the four cells to a median and interval over seeds, and `all_fits_summary` pools the fits as an
existing thesis table does. `r2d2_pointer` names the existing analysis of the half-Cauchy against the
R2-D2 prior, which is not repeated here.

A run stores only the mean number of leapfrog steps per transition of each fit. A transition is
saturated when it completes the full tree of depth 6, which takes 63 steps. NumPyro's count includes
the leaves of a last subtree that it abandoned at a turn or a divergence, so an unsaturated transition
can take any number of steps from 1 to 62. The share of saturated transitions is therefore not
recoverable, only bounded (`saturation_bounds`).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import common

AT_CAP = 62.0  # a fit counts as at the tree-depth cap from this mean number of steps, as in Results 5.7
GROUPS = ("native", "ell", "global")  # the parameter groups with their own R-hat and effective size
COLUMNS = (
    "r_hat_max", "n_eff_min", "divergences", "num_steps_mean",
    *(f"{statistic}_{group}" for group in GROUPS for statistic in ("r_hat_max", "n_eff_min")),
)  # read from `iterations.csv` as they are
MEDIANS = ("r_hat_max", "n_eff_min", "divergences", "num_steps_mean", "sat_lo", "sat_hi")


def saturation_bounds(num_steps_mean: float) -> tuple[float, float]:
    """The least and greatest share of a fit's transitions that are saturated, given their mean steps.

    With p the share at 63 steps and the others between 1 and 62, the mean m satisfies
    63p + (1 - p) <= m <= 63p + 62(1 - p), so m - 62 <= p <= (m - 1) / 62, clipped to [0, 1]. NaN gives
    NaN.
    """
    low, high = np.clip([num_steps_mean - 62.0, (num_steps_mean - 1.0) / 62.0], 0.0, 1.0)
    return float(low), float(high)


def sampler_rows(run: common.Run) -> list[dict]:
    """One row per BO iteration: `status`, `COLUMNS`, and what follows from the mean step count.

    `excluded` is 1 where the convergence gate excluded the fit or the fit failed, else 0. `at_cap`
    (0 or 1), `sat_lo` and `sat_hi` are NaN where there is no step count: for the reference methods,
    which have no sampler (their files may hold 0 there), and for a failed fit.
    """
    rows = []
    for stored in run.rows:
        values = {column: float(stored[column]) for column in COLUMNS}
        steps = math.nan if run.method in common.REFERENCE_DIRS else values["num_steps_mean"]
        sat_lo, sat_hi = saturation_bounds(steps)
        rows.append({
            "family": run.family, "method": run.method, "seed": run.seed, "t": int(stored["t"]),
            "status": stored["status"], "excluded": float(stored["status"] == "excluded"), **values,
            "at_cap": math.nan if math.isnan(steps) else float(steps >= AT_CAP),
            "sat_lo": sat_lo, "sat_hi": sat_hi,
        })
    return rows


def _defined(rows: list[dict], column: str) -> np.ndarray:
    values = np.array([row[column] for row in rows])
    return values[~np.isnan(values)]


def _worst_group(row: dict) -> str | None:
    """The group with the largest finite R-hat, the first of `GROUPS` on a tie; None if none is finite."""
    finite = [group for group in GROUPS if math.isfinite(row[f"r_hat_max_{group}"])]
    return max(finite, key=lambda group: row[f"r_hat_max_{group}"], default=None)


def _run_values(rows: list[dict]) -> dict[str, float]:
    """One run's value of each quantity over `rows`; a quantity that is NaN in all of them is left out."""
    values = {"share_excluded": float(np.mean([row["excluded"] for row in rows]))}
    at_cap = _defined(rows, "at_cap")
    if len(at_cap):
        values["share_at_cap"] = float(at_cap.mean())
    for column in MEDIANS:
        defined = _defined(rows, column)
        if len(defined):
            values[column] = float(np.median(defined))
    worst = [_worst_group(row) for row in rows]
    values.update({f"worst_group_{group}": worst.count(group) / len(rows) for group in GROUPS})
    return values


def sampler_summary(rows: list[dict], width: int = 20, origin: int = 20) -> list[dict]:
    """The rows of `sampler_rows`, reduced to one row per (family, cell, bin of t) and quantity.

    The bins are `width` iterations wide from t = `origin`, written "20-39"; earlier rows and the
    reference methods are dropped. A run first gives one number per bin and quantity: the shares of
    its fits that are excluded (`share_excluded`) and at the cap (`share_at_cap`), the median over its
    fits of each of `MEDIANS`, and for each group the share of its iterations where that group has the
    largest finite R-hat (`worst_group_native`, `_ell`, `_global`; these sum to less than 1 where an
    iteration has no finite one). NaN values are left out of all but the first and the last of these.
    `median`, `low` and `high` are `common.seed_interval` over the seeds where the quantity is
    defined, which `n_seeds` counts.
    """
    runs: dict[tuple, dict[int, list[dict]]] = {}
    for row in rows:
        if row["method"] not in common.CELL_DIRS or row["t"] < origin:
            continue
        start = row["t"] - (row["t"] - origin) % width
        key = (row["family"], row["method"], f"{start}-{start + width - 1}")
        runs.setdefault(key, {}).setdefault(row["seed"], []).append(row)

    table = []
    for (family, method, t_bin), by_seed in runs.items():
        cell: dict[str, list[float]] = {}
        for run in by_seed.values():
            for quantity, value in _run_values(run).items():
                cell.setdefault(quantity, []).append(value)
        for quantity, values in cell.items():
            median, low, high = common.seed_interval(np.array(values))
            table.append({"family": family, "method": method, "t_bin": t_bin, "quantity": quantity,
                          "median": median, "low": low, "high": high, "n_seeds": len(values)})
    return table


def all_fits_summary(rows: list[dict]) -> list[dict]:
    """One row per cell, over all its fits in `rows`: every family, seed and iteration pooled.

    This describes the fits and is not an inference with seeds as units: the fits of one run are not
    independent, so no interval is given. The pooling is that of the thesis table it reproduces. The
    medians and the share at the cap are over the fits where the value is defined.
    """
    by_method: dict[str, list[dict]] = {}
    for row in rows:
        if row["method"] in common.CELL_DIRS:
            by_method.setdefault(row["method"], []).append(row)
    return [{
        "method": method, "n_fits": len(fits),
        "share_excluded": float(np.mean([row["excluded"] for row in fits])),
        "median_r_hat_max": float(np.median(_defined(fits, "r_hat_max"))),
        "median_n_eff_min": float(np.median(_defined(fits, "n_eff_min"))),
        "share_at_cap": float(np.mean(_defined(fits, "at_cap"))),
    } for method, fits in by_method.items()]


def r2d2_pointer(repo: Path) -> dict:
    """Where the comparison of the half-Cauchy and R2-D2 priors is, with paths relative to `repo`.

    `labels` are the thesis's labels it feeds, and `n_tables` counts the files in `tables`.
    `FileNotFoundError` names the first path that is missing. Nothing is computed from the files.
    """
    snapshot = "sagp_analysis/r2d2/2026-10-02-1420"
    paths = {"snapshot": snapshot, "report": f"{snapshot}/REPORT.md", "tables": f"{snapshot}/tables",
             "thesis_table": "docs/thesis/tables/study_twins.tex"}
    for path in paths.values():
        if not (Path(repo) / path).exists():
            raise FileNotFoundError(Path(repo) / path)
    return {
        **paths,
        "n_tables": sum(1 for path in (Path(repo) / paths["tables"]).glob("[!.]*") if path.is_file()),
        "labels": ["subsec:exp-r2d2", "tab:exp-twins", "fig:exp-twin-over-t", "fig:exp-allocation"],
    }
