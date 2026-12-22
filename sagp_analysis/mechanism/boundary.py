"""Boundary share, coordinate inheritance and face coverage of the queries (exploratory, analysis A1).

Three readouts of the stored design `X` alone, one row per BO iteration t = n_init .. T-1: how many of
a group's coordinates the query has at 0 or 1, how many it takes over from an earlier point, and which
faces and vertices of the box of active coordinates the queries have reached. `summarize` reduces the
rows of many runs to a median and interval over seeds.

`groups` maps a name to a boolean mask, as `common.coordinate_groups` returns it. A mask is (D,), or
(T, D) for a split that changes with the iteration, such as the model's own active set; a group that
is empty at some t has no row there.
"""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np

import common

BANDS = (0.0, 0.005, 0.05)  # exact; five RAASP sigmas; the band of the thesis's Eq. boundary-volume
NEAR = 5e-3  # the largest move of a coordinate that still counts as near its parent
QUANTITIES = (
    "share", "share_correct_end",
    "share_equal", "share_equal_interior", "share_equal_bound",
    "share_near", "share_new_bound", "share_other",
    "faces_visited", "vertices_visited", "queries_at_a_vertex",
)  # the columns `summarize` reduces


def at_bound(X: np.ndarray, band: float) -> np.ndarray:
    """Whether each value lies within `band` of 0 or 1; with band 0, whether it is exactly 0 or 1."""
    return (X <= band) | (X >= 1.0 - band)


def _identity(run: common.Run, t: int) -> dict:
    return {"family": run.family, "method": run.method, "seed": run.seed, "t": t}


def _members(
    run: common.Run, groups: dict[str, np.ndarray], t: int
) -> Iterator[tuple[str, np.ndarray]]:
    """The groups that are not empty at `t`, each with its mask (D,) there."""
    for name, mask in groups.items():
        members = np.broadcast_to(mask, run.X.shape)[t]
        if members.any():
            yield name, members


def boundary_rows(
    run: common.Run, groups: dict[str, np.ndarray], x_star: np.ndarray | None = None
) -> list[dict]:
    """Per iteration, group and band of `BANDS`, the `share` of the group's coordinates at a bound.

    With `x_star`, a group whose coordinates all have their optimum at 0 or 1 (to 1e-9, as in
    `coordinate_groups`) also gets `share_correct_end`, the share at the end where the optimum is.
    Other groups lack that key.
    """
    rows = []
    for t in range(run.n_init, len(run.X)):
        x = run.X[t]
        for name, members in _members(run, groups, t):
            has_correct_end = x_star is not None and at_bound(x_star[members], 1e-9).all()
            for band in BANDS:
                row = {**_identity(run, t), "group": name, "band": band,
                       "n_coords": int(members.sum()),
                       "share": float(at_bound(x, band)[members].mean())}
                if has_correct_end:
                    correct = np.where(x_star > 0.5, x >= 1.0 - band, x <= band)
                    row["share_correct_end"] = float(correct[members].mean())
                rows.append(row)
    return rows


def inheritance_rows(run: common.Run, groups: dict[str, np.ndarray]) -> list[dict]:
    """Per iteration and group, the shares of coordinates by how they relate to the query's parent.

    The parent is the earlier point, initial design included, with the most coordinates exactly equal
    to the query's over all D; ties go to the later point, so a query that shares no coordinate with
    any point has parent t - 1. Each coordinate is the first that applies of `equal` (the same float
    as the parent's), `new_bound` (at 0 or 1, where the parent is not at that end), `near` (within
    `NEAR` of the parent's) and `other`, so the four shares sum to 1.

    `share_equal` is the sum of `share_equal_interior`, where the shared value lies strictly inside
    (0, 1), and `share_equal_bound`, where both are at the same bound. Only the former is evidence of
    inheritance: two points pushed to the bounds independently agree there by chance, and the parent is
    chosen among all earlier points to agree the most.
    """
    rows = []
    for t in range(run.n_init, len(run.X)):
        x = run.X[t]
        n_equal = (run.X[:t] == x).sum(axis=1)
        parent = int(np.flatnonzero(n_equal == n_equal.max())[-1])
        equal, bound = run.X[parent] == x, at_bound(x, 0.0)
        new_bound = ~equal & bound
        near = ~equal & ~new_bound & (np.abs(x - run.X[parent]) <= NEAR)
        kinds = {"equal": equal, "equal_interior": equal & ~bound, "equal_bound": equal & bound,
                 "near": near, "new_bound": new_bound,
                 "other": ~(equal | new_bound | near)}
        for name, members in _members(run, groups, t):
            rows.append({**_identity(run, t), "group": name, "n_coords": int(members.sum()),
                         "parent": parent,
                         **{f"share_{k}": float(v[members].mean()) for k, v in kinds.items()}})
    return rows


def face_rows(run: common.Run, groups: dict[str, np.ndarray]) -> list[dict]:
    """Per iteration, how much of the boundary of the box of `active` coordinates has been visited.

    The counts run over the BO queries up to and including t, not the initial design:
    `faces_visited` of the `n_faces` = 2|S| faces {x_j = 0} and {x_j = 1}, the distinct
    `vertices_visited`, and `queries_at_a_vertex`, the queries with every active coordinate exactly at
    0 or 1. No rows without a group named `active`, or if it is empty. Its mask is (D,): the counts
    are cumulative over one box, so a split that changes with the iteration (T, D) is not accepted.
    """
    if "active" not in groups or not groups["active"].any():
        return []
    queries = run.X[run.n_init:, groups["active"]]
    at_vertex = at_bound(queries, 0.0).all(axis=1)
    rows = []
    for i in range(len(queries)):
        seen = queries[: i + 1]
        vertices = seen[at_vertex[: i + 1]]
        rows.append({
            **_identity(run, run.n_init + i), "n_faces": 2 * queries.shape[1],
            "faces_visited": int((seen == 0.0).any(axis=0).sum() + (seen == 1.0).any(axis=0).sum()),
            "vertices_visited": len({tuple(v) for v in vertices.tolist()}),
            "queries_at_a_vertex": len(vertices),
        })
    return rows


def bin_label(t: int, bins: tuple[tuple[int, int], ...]) -> str | None:
    """The closed interval of `bins` that holds t, written "20-39", or None if none does."""
    return next((f"{a}-{b}" for a, b in bins if a <= t <= b), None)


def summarize(
    rows: list[dict], by: tuple[str, ...] = ("family", "method", "group", "band", "t_bin"),
    bins: tuple[tuple[int, int], ...] = common.T_BINS,
) -> list[dict]:
    """The rows of any readout above, reduced to one row per cell of `by` and quantity.

    A run (family, method, seed) gives one number per cell, its mean over the cell's iterations;
    `median`, `low` and `high` are `common.seed_interval` over those numbers and `n_seeds` counts them.
    The quantities get separate rows because `share_correct_end` may be defined on fewer seeds than
    `share`. `by` names columns of `rows`, or `t_bin`, the `bin_label` of t; with
    `t_bin`, a row whose t is in no bin is dropped. Rows of `inheritance_rows` have no `band` and rows
    of `face_rows` neither `band` nor `group`, so they need their own `by`.
    The counts of `face_rows` are cumulative, and a `t_bin` would average them over its iterations:
    reduce them by `t`. `ValueError` unless `by` holds `family` and `method`: runs of different ones
    would count as further seeds.
    """
    if not {"family", "method"} <= set(by):
        raise ValueError(f"`by` must hold family and method, as the unit is a seed of one: {by}")
    cells: dict[tuple, dict[tuple, list[float]]] = {}
    for row in rows:
        if "t_bin" in by:
            label = bin_label(row["t"], bins)
            if label is None:
                continue
            row = {**row, "t_bin": label}
        key = tuple(row[column] for column in by)
        run = (row["family"], row["method"], row["seed"])
        for quantity in QUANTITIES:
            if quantity in row:
                cells.setdefault((*key, quantity), {}).setdefault(run, []).append(row[quantity])
    table = []
    for (*key, quantity), by_run in cells.items():
        per_seed = np.array([np.mean(values) for values in by_run.values()])
        median, low, high = common.seed_interval(per_seed)
        table.append({**dict(zip(by, key)), "quantity": quantity, "median": median, "low": low,
                      "high": high, "n_seeds": len(per_seed)})
    return table
