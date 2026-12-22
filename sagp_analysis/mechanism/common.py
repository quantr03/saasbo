"""Loaders, coordinate groups and guards shared by the exploratory mechanism analyses.

Everything here reads finished run directories in the format `experiments/runlog.py` writes and
changes nothing in them. An analysis takes its runs from `load_run` or `iter_runs`, which refuse a
directory whose files disagree with each other, its coordinate groups from `coordinate_groups`,
`model_active` or `dominant_mask`, and its intervals from `seed_interval`, so that no two analyses
split or pool differently. Only numpy and the standard library are used; `labels_for` alone imports
`synthobj`.
"""
from __future__ import annotations

import csv
import functools
import json
import math
import sys
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FAMILIES: tuple[str, ...] = (
    "aligned3", "aligned10", "anti_aligned", "decoupled",
    "interaction_g0.00", "interaction_g0.25", "interaction_g0.50", "interaction_g0.75",
)
BENCH_TASKS = ("rover", "mopta08", "lasso-dna")
CELL_DIRS = ("additive-amplitude", "additive-lengthscale", "product-amplitude", "product-lengthscale")
REFERENCE_DIRS = ("dsp_map", "oracle_S", "sobol")
SHORT = {"additive-amplitude": "AA", "additive-lengthscale": "AL",
         "product-amplitude": "PA", "product-lengthscale": "PL"}
T_BINS = ((20, 39), (40, 99), (100, 199))
T_GRID = (20, 30, 40, 60, 80, 100, 125, 150, 175, 199)


@dataclass(frozen=True)
class Run:
    """One finished run. `method` is the directory's spelling (`additive-amplitude`)."""

    dir: Path
    family: str
    method: str
    seed: int
    D: int
    n_init: int
    S: tuple[int, ...]  # empty on Bencher, where f_star and gamma are NaN
    f_star: float
    gamma: float
    device: str
    X: np.ndarray  # (T, D), from checkpoint.npz as are y and f
    y: np.ndarray  # (T,), noisy
    f: np.ndarray  # (T,), noise-free
    rows: list[dict[str, str]]  # iterations.csv without the x_* columns, t = n_init .. T-1


def guard_out(out: Path, *runs: Path) -> None:
    """Raise `ValueError` if `out` is, or lies in, one of the `runs` roots, which are only read."""
    resolved = Path(out).resolve()
    for root in runs:
        if resolved.is_relative_to(Path(root).resolve()):
            raise ValueError(f"--out {out} lies in --runs {root}: the stored runs are only read")


# --- loading ---


def load_run(run_dir: Path) -> Run:
    """Read one run, or raise `ValueError` if it is unfinished or its files disagree.

    `iterations.csv` must hold one complete row for each t = n_init .. T-1, whose `x_*` equal the
    checkpoint's `X[t]` exactly and whose `regret` is `f_star - max(f[:t+1])` to 1e-9. The regret is
    not checked where `f_star` is not finite (the Bencher tasks have no known optimum). A damaged
    file, such as a truncated checkpoint, is a `ValueError` too; an absent one is an `OSError`.
    """
    run_dir = Path(run_dir)
    try:
        return _read_run(run_dir)
    except (zipfile.BadZipFile, EOFError, KeyError) as error:
        raise ValueError(f"{run_dir}: damaged file: {type(error).__name__}: {error}") from error


def _read_run(run_dir: Path) -> Run:
    manifest = json.loads((run_dir / "manifest.json").read_text())
    objective = manifest["objective"]
    D, T, n_init = manifest["D"], manifest["T"], manifest["n_init"]
    with np.load(run_dir / "checkpoint.npz") as data:
        X, y, f, t_done = data["X"], data["y"], data["f"], int(data["t_done"])
    if t_done != T - 1 or X.shape != (T, D):
        raise ValueError(f"{run_dir}: t_done = {t_done} and X {X.shape}, expected {T - 1}, {(T, D)}")

    with (run_dir / "iterations.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    # DictReader fills a short row with None and files a long row's surplus under the key None.
    complete = all(None not in row and None not in row.values() for row in rows)
    if not complete or [row["t"] for row in rows] != [str(t) for t in range(n_init, T)]:
        raise ValueError(
            f"{run_dir}: iterations.csv does not hold complete rows for t = {n_init}..{T - 1}"
        )

    logged = np.array([[float(row.pop(f"x_{j}")) for j in range(D)] for row in rows])
    differs = (logged != X[n_init:]).any(axis=1)
    if differs.any():
        t = n_init + int(np.argmax(differs))
        raise ValueError(f"{run_dir}: the x_* columns of row t = {t} differ from the checkpoint's X")

    f_star = float(objective["f_star"])
    if math.isfinite(f_star):
        regret = np.array([float(row["regret"]) for row in rows])
        error = np.abs(regret - (f_star - np.maximum.accumulate(f)[n_init:]))
        if not (error <= 1e-9).all():
            raise ValueError(f"{run_dir}: regret is not f_star - max f (largest error {error.max()})")

    return Run(
        dir=run_dir, family=manifest["family"], method=manifest["method"].replace("/", "-"),
        seed=manifest["seed"], D=D, n_init=n_init, S=tuple(objective["S"]), f_star=f_star,
        gamma=float(objective["gamma"]), device=manifest["env"]["jax_device"], X=X, y=y, f=f, rows=rows,
    )


def _run_dirs(
    root: Path, families: Iterable[str], methods: Iterable[str], seeds: Iterable[int]
) -> Iterator[tuple[str, str, int, Path]]:
    methods, seeds = tuple(methods), tuple(seeds)
    for family in families:
        for method in methods:
            for seed in seeds:
                yield family, method, seed, Path(root) / family / method / f"seed{seed:02d}"


def iter_runs(
    root: Path, families: Iterable[str], methods: Iterable[str], seeds: Iterable[int]
) -> Iterator[Run]:
    """The runs of the grid that exist, in grid order.

    A directory that is absent is skipped, and `inventory` is where it shows; one that is present
    but fails `load_run`'s checks raises.
    """
    for *_, run_dir in _run_dirs(root, families, methods, seeds):
        if run_dir.is_dir():
            yield load_run(run_dir)


def inventory(
    root: Path, families: Iterable[str], methods: Iterable[str], seeds: Iterable[int]
) -> list[dict]:
    """One row per run of the grid, present or not.

    `expected` is 1, `found` whether the directory exists and `complete` whether `load_run` accepts
    it, all as 0 or 1 so that their sums are the counts of runs; `n_samples` counts its sample files
    and `n_coords_rows` the data rows of its `coords.csv`. `reason` says why a run is not complete,
    and is empty for one that is.
    """
    table = []
    for family, method, seed, run_dir in _run_dirs(root, families, methods, seeds):
        reason = "" if run_dir.is_dir() else "no run directory"
        if not reason:
            try:
                load_run(run_dir)
            except (OSError, ValueError) as error:
                reason = str(error)
        coords = run_dir / "coords.csv"
        n_coords_rows = 0
        if coords.exists():
            with coords.open("rb") as handle:  # no field holds a line break; damaged text may not decode
                n_coords_rows = max(0, sum(1 for _ in handle) - 1)
        table.append({
            "family": family, "method": method, "seed": seed,
            "expected": 1, "found": int(run_dir.is_dir()), "complete": int(not reason),
            "n_samples": len(list(run_dir.glob("samples/t*.npz"))), "n_coords_rows": n_coords_rows,
            "reason": reason,
        })
    return table


def load_draws(run: Run, t: int) -> dict[str, np.ndarray] | None:
    """The float sites of `samples/t###.npz`, or None if iteration `t` has no file.

    The file's `status`, `nuts_attempts` and `schema_version` are not draws and are dropped. A file
    is absent for every `sobol` iteration and for a reference's iteration whose fit fell back.
    """
    path = run.dir / "samples" / f"t{t:03d}.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        arrays = {name: data[name] for name in data.files}
    return {name: a for name, a in arrays.items() if np.issubdtype(a.dtype, np.floating)}


def native_site(draws: dict[str, np.ndarray]) -> str:
    """The site holding the model's own sparsity parameter: `a_sq`, or else the inverse squared
    lengthscale."""
    for site in ("a_sq", "kernel_inv_length_sq"):
        if site in draws:
            return site
    raise ValueError(f"no sparsity parameter among the sites {sorted(draws)}")


# --- coordinate groups ---


def labels_for(run: Run, repo: Path) -> tuple[np.ndarray, tuple[tuple[int, int], ...]]:
    """The maximizer (D,) and the interaction pairs of the run's synthetic objective, which is
    rebuilt with the `synthobj` of `repo`.

    `ValueError` if the rebuilt `f_star` is not the manifest's to 1e-4.
    """
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from synthobj.families import make_family

    labels = make_family(run.family, run.seed, D=run.D).labels
    if not abs(labels.f_star - run.f_star) <= 1e-4:
        raise ValueError(f"{run.dir}: rebuilt f_star {labels.f_star}, the manifest has {run.f_star}")
    return labels.x_star, labels.pairs


def x_star_for(run: Run, repo: Path) -> np.ndarray:
    """The maximizer (D,) alone, with the check of `labels_for`."""
    return labels_for(run, repo)[0]


def _mask(D: int, members: Iterable[int]) -> np.ndarray:
    return np.isin(np.arange(D), list(members))


def coordinate_groups(
    run: Run, x_star: np.ndarray | None, *, pairs: tuple[tuple[int, int], ...] = ()
) -> dict[str, np.ndarray]:
    """The true split of the coordinates, as boolean masks (D,): `active` (the objective's S) and
    `inactive`.

    With `x_star`, S divides into `active_opt_bound` and `active_opt_interior` by whether the optimum
    lies within 1e-9 of 0 or 1. With the objective's interaction `pairs`, it also divides into
    `active_paired` and `active_unpaired`; a caller that has a run with `gamma > 0` passes them.
    `ValueError` if S is empty, since on the Bencher tasks the true split is unknown.
    """
    if not run.S:
        raise ValueError(f"{run.dir}: the objective has no known active set")
    active = _mask(run.D, run.S)
    groups = {"active": active, "inactive": ~active}
    if x_star is not None:
        at_bound = (np.abs(x_star) <= 1e-9) | (np.abs(x_star - 1.0) <= 1e-9)
        groups["active_opt_bound"] = active & at_bound
        groups["active_opt_interior"] = active & ~at_bound
    if pairs:
        paired = _mask(run.D, (j for pair in pairs for j in pair))
        groups["active_paired"] = active & paired
        groups["active_unpaired"] = active & ~paired
    return groups


@functools.lru_cache(maxsize=4)
def _p_active(path: Path) -> dict[int, dict[int, float]]:
    """`coords.csv`'s `p_active` by t and coordinate; cached, as callers ask for one t at a time.

    The cache is keyed by the path alone, so a file rewritten within one process is not read again.
    """
    table: dict[int, dict[int, float]] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            table.setdefault(int(row["t"]), {})[int(row["i"])] = float(row["p_active"])
    return table


def model_active(run: Run, t: int) -> np.ndarray | None:
    """Which coordinates the run's own model holds active at `t`: `p_active >= 0.5`, as a mask (D,).

    None where `coords.csv` has no readout: every `sobol` iteration, and an iteration without a fit.
    """
    path = run.dir / "coords.csv"
    if not path.exists() or t not in _p_active(path):
        return None
    p_active = _p_active(path)[t]
    return np.array([p_active[j] for j in range(run.D)]) >= 0.5


def dominant_mask(dsp_runs: list[Run], top_frac: float = 0.10, min_seeds: int = 3) -> np.ndarray:
    """Papenmeier et al.'s split of the coordinates of a task without a known active set.

    In one run, a coordinate is secondary if more than half of the best `top_frac` of the points
    (those of largest `y`, among all T) have it at exactly 0.0 or 1.0, and dominant otherwise. The
    mask (D,) is True where a coordinate is dominant in at least `min_seeds` of the runs.
    """
    n_dominant = np.zeros(dsp_runs[0].D, dtype=int)
    for run in dsp_runs:
        n_best = max(1, round(top_frac * len(run.y)))
        best = run.X[np.argsort(-run.y, kind="stable")[:n_best]]
        share_at_bound = ((best == 0.0) | (best == 1.0)).mean(axis=0)
        n_dominant += share_at_bound <= 0.5
    return n_dominant >= min_seeds


# --- intervals and tables ---


def seed_interval(
    by_seed: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """The median of one value per seed, and the 2.5 % and 97.5 % points of its bootstrap over seeds."""
    values = np.asarray(by_seed, dtype=float)
    resampled = np.random.default_rng(seed).choice(values, size=(n_boot, len(values)))
    low, high = np.quantile(np.median(resampled, axis=1), [0.025, 0.975])
    return float(np.median(values)), float(low), float(high)


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write `rows` with the union of their keys as columns, in order of first appearance.

    A key a row lacks is left empty. `ValueError` if there are no rows, since the file would have no
    header.
    """
    if not rows:
        raise ValueError(f"no rows to write to {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)
