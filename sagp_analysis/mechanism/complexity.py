"""Regret against the number of active coordinates, and the gap to the oracle (exploratory, analysis A6).

`regret_rows` reads one run's log regret at the grid of iterations, and `size_contrast` compares it
between the families with 3 and with 10 active coordinates, and with `oracle_S`, the method that is
given the active set, on the same objectives. The p-values are exploratory and not corrected for the
number of comparisons.
"""
from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
from scipy import stats

import common

REGRET_FLOOR = 1e-8  # as in sagp_analysis/r2d2/latest/analyze.py
SMALL, LARGE = "aligned3", "aligned10"  # the families that `size_contrast` compares
ORACLE = "oracle_S"


def regret_rows(run: common.Run, ts: Iterable[int] | None = None) -> list[dict]:
    """`z` = log10 of the simple regret, floored at `REGRET_FLOOR`, at each t of `ts`.

    `ts` is `common.T_GRID` by default. A grid point the run does not reach has no row, and neither
    has a NaN regret, which every iteration has on a task without a known optimum.
    """
    ts = common.T_GRID if ts is None else tuple(ts)
    rows = []
    for stored in run.rows:
        t, regret = int(stored["t"]), float(stored["regret"])
        if t in ts and not math.isnan(regret):
            rows.append({"family": run.family, "method": run.method, "seed": run.seed, "t": t,
                         "z": math.log10(max(regret, REGRET_FLOOR))})
    return rows


def size_contrast(rows: list[dict]) -> list[dict]:
    """Two contrasts of the rows of `regret_rows`, told apart by `kind`.

    `size`, per method and t: the median z over seeds on `aligned3` and on `aligned10`, their
    `difference` (`aligned10` minus `aligned3`) and the two-sided Mann-Whitney `p`. The test is
    unpaired because equal seeds of the two families are different functions. It is exact if no two
    of the values tie; with ties, scipy's default applies, the normal approximation.

    `oracle_gap`, per family, method and t: the gap z(method) - z(`oracle_S`), paired over the seeds
    both have, so a negative gap means that the method has the lower regret. `median`, `low` and `high`
    are `common.seed_interval`; `p` is the exact two-sided sign test on `n_negative` of the
    `n_seeds - n_ties` seeds with a nonzero gap, and 1 if there are none.

    A contrast with one side absent has no row.
    """
    cells: dict[tuple, dict[int, float]] = {}
    for row in rows:
        cells.setdefault((row["family"], row["method"], row["t"]), {})[row["seed"]] = row["z"]

    table = []
    for (family, method, t), by_seed in cells.items():
        if family != SMALL or (LARGE, method, t) not in cells:
            continue
        small, large = list(by_seed.values()), list(cells[LARGE, method, t].values())
        test = "exact" if len({*small, *large}) == len(small) + len(large) else "auto"
        medians = float(np.median(small)), float(np.median(large))
        table.append({
            "kind": "size", "method": method, "t": t,
            f"median_{SMALL}": medians[0], f"median_{LARGE}": medians[1],
            "difference": medians[1] - medians[0],
            f"n_{SMALL}": len(small), f"n_{LARGE}": len(large),
            "p": float(stats.mannwhitneyu(large, small, alternative="two-sided",
                                          method=test).pvalue),
        })
    for (family, method, t), by_seed in cells.items():
        oracle = cells.get((family, ORACLE, t), {})
        gaps = np.array([z - oracle[seed] for seed, z in by_seed.items() if seed in oracle])
        if method == ORACLE or len(gaps) == 0:
            continue
        median, low, high = common.seed_interval(gaps)
        n_negative, n_nonzero = int((gaps < 0).sum()), int((gaps != 0).sum())
        table.append({
            "kind": "oracle_gap", "family": family, "method": method, "t": t,
            "median": median, "low": low, "high": high, "n_seeds": len(gaps),
            "n_negative": n_negative, "n_ties": len(gaps) - n_nonzero,
            "p": float(stats.binomtest(n_negative, n_nonzero).pvalue) if n_nonzero else 1.0,
        })
    return table
