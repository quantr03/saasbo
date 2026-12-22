"""The Tier A tables: every readout of the stored runs that needs no replay and no new fit.

    python tier_a.py tables   --runs R --out O --repo P (--family F | --bench-task T) [--smoke]
    python tier_a.py infogain --runs R --out O --repo P  --family F                   [--smoke]
    python tier_a.py merge    --runs R [R ...] --out O --repo P

`tables` and `infogain` read the runs of one objective family, or of one Bencher task, and write
`O/parts/<table>__<family or task>.csv`; `merge` concatenates the parts into `O/tables/<table>.csv` and
adds what needs all families. The analyses are exploratory, outside the preregistered SQ1 to SQ3.
`NOTES` says what each table holds and how far it can be read, and `merge` writes it beside the tables.

The runs are only read, and an `--out` inside them is refused. A run that is absent or unfinished, or
of which any file that a job reads is damaged, is left out of all of that job's tables, and the job goes
on. `tables` and `infogain` first read the same files of a run in full (`read_files`), so both leave out
the same runs. `inventory` says why; the check `runs_failed` counts those whose damage shows only after
`common.load_run` has accepted them. A table without rows has no file. A job that could use no run of its
scope writes what it knows and exits 1, so that no job that depends on it goes on with nothing.
Draw-based tables describe the draws the BO loop used, many of whose fits failed the convergence check,
and carry `share_fits_ok`. The unit is a seed: a run gives one number per cell, and the intervals are
bootstraps over seeds.

The cross-checks compare the output with facts that are known in advance. They never raise: one that
fails is a row of `crosschecks` with `passed` 0, and one that does not apply has `passed` empty.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import traceback
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import boundary  # noqa: E402
import common  # noqa: E402
import complexity  # noqa: E402
import hyper  # noqa: E402
import otsd  # noqa: E402
import sampler  # noqa: E402

METHODS = common.CELL_DIRS + common.REFERENCE_DIRS
BENCH_METHODS = tuple(method for method in METHODS if method != "oracle_S")
MODEL_METHODS = tuple(method for method in METHODS if method != "sobol")
SMOKE_METHODS = ("additive-amplitude", "sobol", "dsp_map")
# Ruling R21: the diagonal of product-amplitude's kernel is a product over all D coordinates, so its
# factorization is the likeliest to fail.
SMOKE_INFOGAIN_METHODS = ("additive-amplitude", "product-amplitude")
N_SEEDS, N_BENCH_SEEDS = 10, 5
SCOPES = common.FAMILIES + common.BENCH_TASKS  # the order of the merged tables

PRIOR_SETTINGS = {"alpha": None, "ell_prior": [0.0, 1.5]}  # what `prior_draws` assumes of a run
SPACES = ("active", "inactive", "dominant", "secondary")  # the given groups with a tour of their own

# The share of a run's S that its incumbent has at a bound, on `aligned10`: the October narrative's
# incumbent_boundary_summary.csv, read on Triton on 2026-12-22.
INCUMBENT_SHARE = {"additive-amplitude": 0.50, "additive-lengthscale": 0.51}
# The inactive exact-bound shares first seen in the laptop's copies of the runs, on `LEAD_FAMILIES`.
LEAD_FAMILIES = ("aligned3", "decoupled")
LEAD = {"additive-amplitude": "0.75-0.78", "additive-lengthscale": "0.96",
        "product-amplitude": "0.82-0.85", "product-lengthscale": "0.78-0.96",
        "dsp_map": "0.25-0.30", "oracle_S": "0.00", "sobol": "0.00"}
# The half-Cauchy rows of docs/thesis/tables/study_diagnostics_cost.tex as printed: gate-excluded,
# median max R-hat, median min ESS, at tree cap. The tolerance is half a unit of the last digit.
DIAGNOSTICS = {
    "additive-amplitude": {"share_excluded": 1.000, "median_r_hat_max": 1.511,
                           "median_n_eff_min": 5.9, "share_at_cap": 0.997},
    "product-lengthscale": {"share_excluded": 0.512, "median_r_hat_max": 1.095,
                            "median_n_eff_min": 23.9, "share_at_cap": 0.949},
}
DIAGNOSTICS_TOLERANCE = {"share_excluded": 0.0005, "median_r_hat_max": 0.0005,
                         "median_n_eff_min": 0.05, "share_at_cap": 0.0005}
N_CELL_FITS = 14_400  # the fits of one cell that the table pools: 8 families, 10 seeds, 180 iterations
FINAL_REGRET = "docs/thesis/tables/study_final_regret.tex"

_DRAWS = "The draws are those the loop used, not a posterior: read them beside share_fits_ok."
_SPLIT = ("On the Bencher tasks no active set is known. The dominant/secondary split is defined from "
          "where the best points of dsp_map sit on the border")
_MODEL = ("The rows of model_active and model_inactive depend on the draws the loop used, through "
          "p_active, unlike those of the objective's own groups. The share of a cell's fits that passed "
          "the convergence check is, on the synthetic families, 1 minus share_excluded in "
          "sampler_all_fits.")
_PASSED = ("Restricted to the fits that passed the convergence check. On the synthetic families the "
           "amplitude cells pass in none of their fits, so for them it is empty by the data.")
NOTES = {
    "inventory": "Exploratory analyses: the runs expected, found and complete, and why one was "
                 "left out. A run whose draws or readouts could not be read is not complete.",
    "boundary_by_t": "Exploratory. Share of a group's coordinates at 0 or 1, to within band, at each "
                     f"iteration. {_SPLIT}, so a share split that way is circular and is shown only "
                     f"beside the unsplit share (group all). {_MODEL}",
    "boundary_per_run": "Exploratory. The same shares per run, averaged over the n_iterations of a bin "
                        f"in which the group is not empty. {_SPLIT}, so a share split that way is "
                        "circular and is shown only beside the unsplit share (group all). "
                        f"{_MODEL}",
    "inheritance_by_bin": "Exploratory. Shares of a group's coordinates by their relation to the "
                          "query's parent. share_equal is the sum of share_equal_interior and "
                          "share_equal_bound, and only share_equal_interior is evidence of inheritance: "
                          "points pushed to the bounds agree there by chance. With D = 100 and t from 100, "
                          "independent made-up queries with 80 % of their coordinates at a random bound have "
                          "share_equal 0.43, and with 95 % 0.58, all of it at the bounds. "
                          f"{_SPLIT}, so the shares at the bounds split that way are "
                          f"circular. {_MODEL}",
    "faces_by_t": "Exploratory. Faces and vertices of the box of active coordinates visited by the BO "
                  "queries up to t.",
    "otsd_by_t": "Exploratory. Observation traveling salesman distance of the points up to t, and its "
                 "ratio to the sobol run of the same seed. The model spaces use the method's own mask "
                 f"at the last iteration, for the sobol run too. {_MODEL}",
    "sampler_per_fit": "Exploratory. The sampler's state in each fit of the four cells.",
    "sampler_by_bin": "Exploratory. The sampler's state per bin of iterations.",
    "sampler_all_fits": "Exploratory. All fits of a cell pooled, on the synthetic families: a "
                        "description of the fits, not an inference over seeds.",
    "regret": "Exploratory. log10 simple regret (z) per run; median_regret is the raw regret's median "
              "over the seeds, at the last iteration only.",
    "size_contrast": "Exploratory, with p-values that are not corrected. Regret on aligned10 against "
                     "aligned3, and against oracle_S.",
    "trajectory_by_t": f"Exploratory. log10 of each site over a group's coordinates. {_DRAWS}",
    "contraction_by_t": f"Exploratory. The draws against the prior, on the log scale. {_DRAWS} The "
                        "local scales are compared only on groups not defined from the same draws, "
                        "because on model_active and model_inactive the comparison would measure the "
                        "selection; the lengthscale cells therefore have no rows there.",
    "contraction_by_t_okfits": f"Exploratory. The table contraction_by_t again. {_PASSED}",
    "dominant": f"Exploratory. {_SPLIT}; one row per coordinate, with the flag of each seed.",
    "infogain_per_fit": f"Exploratory. Information gain against its ceiling, one row per fit. {_DRAWS}",
    "infogain_by_t": f"Exploratory. Information gain against its ceiling. {_DRAWS}",
    "infogain_by_t_okfits": f"Exploratory. The table infogain_by_t again. {_PASSED}",
    "crosschecks": "Checks of the exploratory tables against facts known in advance; passed is empty "
                   "where a check does not apply or is not one of pass or fail.",
}

Labels = Callable[[common.Run, Path], tuple[np.ndarray, tuple[tuple[int, int], ...]]]


@dataclass(frozen=True)
class Grid:
    """The iterations the tables are read at. The command line always uses these defaults; tests on
    shorter runs replace them."""

    ts: tuple[int, ...] = common.T_GRID
    bins: tuple[tuple[int, int], ...] = common.T_BINS
    design_t: int = 19  # the last point of the initial design
    check_t: int = 100  # where the draws are checked against `coords.csv` and the kernel's diagonal
    smoke_ts: tuple[int, ...] = (20, 100, 199)  # of `infogain --smoke`
    sampler_bins: tuple[int, int] = (20, 20)  # width and origin


@dataclass(frozen=True)
class Case:
    """One run and its coordinate groups, by where they come from."""

    run: common.Run
    given: dict[str, np.ndarray]  # (D,), not defined from the run's own draws
    model: dict[str, np.ndarray]  # (T, D), thresholds of the run's own draws; empty for `sobol`
    whole: dict[str, np.ndarray] = field(default_factory=dict)  # `all`, on a Bencher task
    x_star: np.ndarray | None = None

    @property
    def groups(self) -> dict[str, np.ndarray]:
        return {**self.whole, **self.given, **self.model}


# --- files ---


def write_table(path: Path, rows: list[dict]) -> None:
    """Write `rows`, or, if there are none, remove the file an earlier call may have left."""
    if rows:
        common.write_csv(path, rows)
    else:
        path.unlink(missing_ok=True)
    print(f"{path.name}: {len(rows)} rows" if rows else f"{path.name}: no rows, not written", flush=True)


def _read_table(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _typed(row: dict[str, str]) -> dict:
    """A row read from a file, with its numbers as numbers."""
    def value(text: str):
        for kind in (int, float):
            try:
                return kind(text)
            except ValueError:
                pass
        return text
    return {column: value(text) for column, text in row.items()}


# --- runs and groups ---


def load_runs(
    root: Path, scope: str, methods: Iterable[str], seeds: Iterable[int]
) -> tuple[list[dict], list[common.Run]]:
    """The inventory of one family or task, and the runs it counts as complete, in its order."""
    inventory = common.inventory(root, (scope,), methods, seeds)
    runs = [run for row in inventory if row["complete"]
            for run in common.iter_runs(root, (scope,), (row["method"],), (row["seed"],))]
    return inventory, runs


def refuse_other_priors(inventory: list[dict], runs: list[common.Run]) -> set[Path]:
    """The directories of the cells' runs whose prior is not the one `prior_draws` samples.

    The reason goes into the run's row of `inventory`. Such a run is left out of the contraction only.
    """
    refused = set()
    complete = [row for row in inventory if row["complete"]]
    for row, run in zip(complete, runs, strict=True):
        if run.method not in common.CELL_DIRS:
            continue
        manifest = json.loads((run.dir / "manifest.json").read_text())
        found = {name: manifest.get(name, "absent") for name in PRIOR_SETTINGS}
        if found != PRIOR_SETTINGS:
            settings = ", ".join(f"{name} = {value}" for name, value in found.items())
            row["reason"] = f"left out of the contraction: {settings}"
            refused.add(run.dir)
    return refused


def model_groups(run: common.Run) -> dict[str, np.ndarray]:
    """`model_active` and `model_inactive` as masks (T, D), both all False at a t without a readout;
    empty for a run that has none."""
    masks = [common.model_active(run, t) for t in range(len(run.X))]
    if all(mask is None for mask in masks):
        return {}
    nothing = np.zeros(run.D, dtype=bool)
    return {"model_active": np.stack([nothing if mask is None else mask for mask in masks]),
            "model_inactive": np.stack([nothing if mask is None else ~mask for mask in masks])}


def synthetic_case(run: common.Run, repo: Path, labels: Labels) -> Case:
    x_star, pairs = labels(run, repo)
    return Case(run, common.coordinate_groups(run, x_star, pairs=pairs), model_groups(run), x_star=x_star)


def bench_case(run: common.Run, dominant: np.ndarray | None) -> Case:
    given = {} if dominant is None else {"dominant": dominant, "secondary": ~dominant}
    return Case(run, given, model_groups(run), whole={"all": np.ones(run.D, dtype=bool)})


def dominant_split(
    runs: list[common.Run], scope: str, min_seeds: int
) -> tuple[np.ndarray | None, list[dict]]:
    """The mask of the dominant coordinates of a task, from its `dsp_map` runs, and its table.

    The split is defined from where the best points sit on the border, so a boundary share split by it
    is circular (exploratory; `NOTES`). None without a `dsp_map` run.
    """
    dsp_runs = [run for run in runs if run.method == "dsp_map"]
    if not dsp_runs:
        return None, []
    mask = common.dominant_mask(dsp_runs, min_seeds=min_seeds)
    secondary = {f"secondary_seed{run.seed:02d}": ~common.dominant_mask([run], min_seeds=1)
                 for run in dsp_runs}
    return mask, [{"family": scope, "i": i, "dominant": int(mask[i]), "min_seeds": min_seeds,
                   **{name: int(flags[i]) for name, flags in secondary.items()}}
                  for i in range(len(mask))]


# --- the rows of one run ---


def cell_priors(runs: list[common.Run], refused: set[Path]) -> dict[Path, dict[str, np.ndarray]]:
    """512 prior draws of its cell for each run of the four cells that is not refused, by directory."""
    kept = [run for run in runs if run.method in common.CELL_DIRS and run.dir not in refused]
    if not kept:
        return {}
    from prior_draws import prior_draws  # loads jax and torch

    by_method = {run.method: prior_draws(tuple(run.method.split("-")), run.D, n=512, seed=0)
                 for run in {run.method: run for run in kept}.values()}
    return {run.dir: by_method[run.method] for run in kept}


def contraction_rows(
    case: Case, prior: dict[str, np.ndarray], grid: Grid, only_ok: bool
) -> list[dict]:
    """`hyper.contraction_rows` of a cell's run against its prior.

    Ruling R19: the local scales are compared on the given groups only. A model group thresholds the
    same draws, so there only `kernel_ell` is, as on the unsplit `all` of a Bencher task.
    """
    lengthscale = {site: draws for site, draws in prior.items() if site == "kernel_ell"}
    return [
        *hyper.contraction_rows(case.run, case.given, prior, ts=grid.ts, only_ok=only_ok),
        *hyper.contraction_rows(case.run, {**case.whole, **case.model}, lengthscale, ts=grid.ts,
                                only_ok=only_ok)]


def run_rows(case: Case, prior: dict[str, np.ndarray] | None, grid: Grid) -> dict[str, list[dict]]:
    """Everything the tables take from one run, before any reduction over seeds.

    `prior` is None for a run without a contraction. The optimum is passed to `boundary_rows` for the
    given groups only: whether a model group consists of coordinates with their optimum at a bound
    changes with its draws.
    """
    run = case.run
    return {
        "boundary": [*boundary.boundary_rows(run, {**case.whole, **case.given}, case.x_star),
                     *boundary.boundary_rows(run, case.model)],
        "inheritance": boundary.inheritance_rows(run, case.groups),
        "faces": [row for row in boundary.face_rows(run, case.given) if row["t"] in grid.ts],
        "otsd": otsd.otsd_rows(run, {k: mask for k, mask in case.given.items() if k in SPACES}),
        "sampler": sampler.sampler_rows(run) if run.method in common.CELL_DIRS else [],
        "regret": complexity.regret_rows(run, ts=grid.ts),
        "trajectory": [{**row, "share_fits_ok": float(row["status"] == "ok")}
                       for row in hyper.trajectory_rows(run, case.groups) if row["t"] in grid.ts],
        "contraction": [] if prior is None else contraction_rows(case, prior, grid, only_ok=False),
        "contraction_okfits": [] if prior is None else contraction_rows(case, prior, grid, only_ok=True),
    }


def read_files(run: common.Run) -> None:
    """Read all that `tables` takes from the run's files after `common.load_run`, or raise.

    That is the sampler's columns, every sample file and every row of `coords.csv`, whether or not the
    calling job uses them. Both `tables` and `infogain` call this before they compute anything from a
    run, so that a damaged file leaves the run out of both.
    """
    if run.method in common.CELL_DIRS:
        sampler.sampler_rows(run)
    width = len(run.S) if run.method == "oracle_S" else run.D
    for t in range(run.n_init, len(run.X)):
        draws = common.load_draws(run, t)
        if draws is None:
            continue
        common.native_site(draws)
        for site in hyper.VECTOR_SITES:
            if site in draws and draws[site].shape[1:] != (width,):
                raise ValueError(f"{site} has {draws[site].shape[-1]} columns at t = {t}, not {width}")
    model_groups(run)
    coords = run.dir / "coords.csv"
    for row in _read_table(coords) if coords.exists() else []:
        float(row["native_median"])


def _failure(run: common.Run, error: Exception) -> str:
    traceback.print_exc()
    return f"{type(error).__name__}: {error} ({run.dir})"


def compute_runs(
    runs: list[common.Run], make_case: Callable[[common.Run], Case],
    priors: dict[Path, dict[str, np.ndarray]], grid: Grid,
) -> tuple[list[Case], dict[str, list[dict]], dict[Path, str]]:
    """The cases and the pooled `run_rows` of `runs`, and the reason for each run that failed.

    Any exception that a run raises, for one a truncated sample file, leaves out that run alone, with
    all of its rows; the traceback goes to the log.
    """
    cases, rows, failed = [], defaultdict(list), {}
    for run in runs:
        try:
            read_files(run)
            case = make_case(run)
            own = run_rows(case, priors.get(run.dir), grid)
        except Exception as error:
            failed[run.dir] = _failure(run, error)
            continue
        cases.append(case)
        for name, table in own.items():
            rows[name] += table
    return cases, rows, failed


# --- the parts of `tables` ---


def boundary_by_t(rows: list[dict]) -> list[dict]:
    return boundary.summarize(rows, by=("family", "method", "group", "band", "t"))


def boundary_per_run(rows: list[dict], bins: tuple[tuple[int, int], ...]) -> list[dict]:
    """Per run, group, band and bin of t, the mean `share` over the `n_iterations` where the group is
    not empty, and on `active_opt_bound` the mean `share_correct_end`."""
    by = ("family", "method", "seed", "group", "band")
    cells: dict[tuple, list[dict]] = {}
    for row in rows:
        label = boundary.bin_label(row["t"], bins)
        if label is not None:
            cells.setdefault((*(row[column] for column in by), label), []).append(row)
    table = []
    for key, cell in cells.items():
        row = {**dict(zip((*by, "t_bin"), key)), "n_iterations": len(cell),
               "share": float(np.mean([r["share"] for r in cell]))}
        if row["group"] == "active_opt_bound":
            row["share_correct_end"] = float(np.mean([r["share_correct_end"] for r in cell]))
        table.append(row)
    return table


def faces_by_t(rows: list[dict]) -> list[dict]:
    """The face counts, beside `n_faces` = 2|S|, which is the same for a family's seeds."""
    return boundary.summarize(rows, by=("family", "method", "n_faces", "t"))


def otsd_by_t(cases: list[Case], rows: list[dict], grid: Grid) -> list[dict]:
    """`otsd.summarize` of `rows`, and of the spaces of each method's own active and inactive set.

    A model space is that of the run's last iteration, and the `sobol` run of the same seed is
    projected onto it too, so its ratio compares like with like. A run whose last fit failed has none.
    """
    ts = (grid.design_t, *grid.ts)
    table = otsd.summarize(rows, [row for row in rows if row["method"] == "sobol"], ts=ts)
    sobol = {case.run.seed: case.run for case in cases if case.run.method == "sobol"}

    def project(run: common.Run, spaces: dict[str, np.ndarray]) -> list[dict]:
        return [row for row in otsd.otsd_rows(run, spaces) if row["space"] != "full"]

    for method in dict.fromkeys(case.run.method for case in cases if case.model):
        own, reference = [], []
        for case in cases:
            if case.run.method == method:
                last = {name: mask[-1] for name, mask in case.model.items()}
                own += project(case.run, last)
                if case.run.seed in sobol:
                    reference += project(sobol[case.run.seed], last)
        table += otsd.summarize(own, reference, ts=ts)
    return table


def regret(cases: list[Case], rows: list[dict], grid: Grid) -> list[dict]:
    """The rows of `complexity.regret_rows`; those of the grid's last t get `median_regret`, the median
    over the method's seeds of the raw regret there, which the thesis's table of final regrets reports."""
    last: dict[str, list[float]] = {}
    for case in cases:
        last.setdefault(case.run.method, []).extend(
            float(stored["regret"]) for stored in case.run.rows if int(stored["t"]) == grid.ts[-1])
    return [{**row, "median_regret": float(np.median(last[row["method"]]))}
            if row["t"] == grid.ts[-1] else row for row in rows]


def trajectory_by_t(rows: list[dict]) -> list[dict]:
    return hyper.summarize(rows, by=("family", "method", "group", "site", "t"),
                           quantities=("median", "q25", "q75", "share_fits_ok"))


def contraction_by_t(rows: list[dict]) -> list[dict]:
    return hyper.summarize(rows, by=("family", "method", "group", "site", "t"),
                           quantities=("contraction", "ks", "shift", "within_sd", "share_fits_ok"))


# --- the cross-checks of `tables` ---


def _check(check: str, scope: str, value, expected, tolerance, passed: bool | None,
           note: str = "") -> dict:
    """One row of `crosschecks`; `passed` is None where the check does not apply."""
    return {"check": check, "scope": scope, "value": value, "expected": expected,
            "tolerance": tolerance, "passed": "" if passed is None else int(passed), "note": note}


def _within(value: float, expected: float, tolerance: float) -> bool:
    """Whether they agree to the tolerance, whose edge is not lost to rounding. False for NaN."""
    return bool(abs(value - expected) <= tolerance * (1 + 1e-9))


def failed_check(failed: dict[Path, str], scope: str) -> dict:
    """No run failed while its rows were computed."""
    runs = " ".join(f"{run_dir.parent.name}/{run_dir.name}: {reason};"
                    for run_dir, reason in failed.items())
    return _check("runs_failed", scope, len(failed), 0, 0, not failed,
                  runs or "runs refused on loading are not counted here but in inventory")


def sobol_checks(cases: list[Case], rows: list[dict], scope: str) -> list[dict]:
    """The `sobol` runs hold no exact 0 or 1, and their normalized tour stays below 1."""
    runs = [case.run for case in cases if case.run.method == "sobol"]
    if not runs:
        return [_check(check, scope, "", expected, "", None, "no sobol run") for check, expected in
                (("sobol_exact_share_zero", 0), ("sobol_otsd_norm_below_one", "< 1"))]
    note = f"{len(runs)} runs"
    n_exact = sum(int(boundary.at_bound(run.X[run.n_init:], 0.0).sum()) for run in runs)
    last = {run.seed: len(run.X) - 1 for run in runs}
    norm = max(row["otsd_norm"] for row in rows if row["method"] == "sobol"
               and row["space"] == "full" and row["t"] == last[row["seed"]])
    return [_check("sobol_exact_share_zero", scope, n_exact, 0, 0, n_exact == 0,
                   f"coordinates of BO queries at exactly 0 or 1, {note}"),
            _check("sobol_otsd_norm_below_one", scope, norm, "< 1", "", norm < 1,
                   f"largest at the last iteration, {note}")]


def shared_design_check(rows: list[dict], scope: str, grid: Grid) -> dict:
    """The tour of the initial design is the same for all methods of a seed."""
    by_seed: dict[int, list[float]] = {}
    for row in rows:
        if row["space"] == "full" and row["t"] == grid.design_t:
            by_seed.setdefault(row["seed"], []).append(row["otsd"])
    spreads = [max(values) - min(values) for values in by_seed.values() if len(values) > 1]
    if not spreads:
        return _check("otsd_shared_design", scope, "", 0, 1e-12, None, "no seed with two methods")
    return _check("otsd_shared_design", scope, max(spreads), 0, 1e-12, _within(max(spreads), 0, 1e-12),
                  f"largest spread over the methods of a seed, {len(spreads)} seeds")


def native_median_checks(cases: list[Case], scope: str, grid: Grid) -> list[dict]:
    """The median of the stored draws is the `native_median` the loop logged, for up to three runs.

    `read_files` has read both files of every run in `cases`, so nothing here raises.
    """
    check, t, tolerance = "native_median_matches_coords", grid.check_t, 1e-9
    cells = [case.run for case in cases if case.run.method in common.CELL_DIRS]
    table = []
    for run in (run for run in cells if run.method == cells[0].method and run.seed in (0, 1, 2)):
        where = f"{scope}/{run.method}/seed{run.seed:02d}/t{t}"
        draws, coords = common.load_draws(run, t), run.dir / "coords.csv"
        logged = {int(row["i"]): float(row["native_median"])
                  for row in (_read_table(coords) if coords.exists() else []) if int(row["t"]) == t}
        if draws is None or len(logged) != run.D:
            table.append(_check(check, where, "", 0, tolerance, None, "no draws or no readout at t"))
            continue
        expected = np.array([logged[j] for j in range(run.D)])
        error = np.abs(np.median(draws[common.native_site(draws)], axis=0) - expected)
        worst = float((error / np.abs(expected)).max())
        table.append(_check(check, where, worst, 0, tolerance, _within(worst, 0, tolerance),
                            "largest relative error over the coordinates"))
    return table or [_check(check, scope, "", 0, tolerance, None, "no run of a cell")]


def incumbent_checks(cases: list[Case]) -> list[dict]:
    """On `aligned10`, the mean share of S that the best BO query has at a bound, by the October
    narrative's definitions (the largest noise-free value; within 1e-9 of 0 or 1)."""
    table = []
    for method, expected in INCUMBENT_SHARE.items():
        shares = []
        for run in (case.run for case in cases if case.run.method == method):
            best = run.X[run.n_init + int(np.argmax(run.f[run.n_init:]))]
            shares.append(float(boundary.at_bound(best[list(run.S)], 1e-9).mean()))
        value = float(np.mean(shares)) if shares else ""
        passed = _within(value, expected, 0.005) if len(shares) == N_SEEDS else None
        table.append(_check("incumbent_share_aligned10", f"aligned10/{method}", value, expected, 0.005,
                            passed, f"mean over {len(shares)} of {N_SEEDS} seeds"))
    return table


def lead_checks(per_run: list[dict], scope: str) -> list[dict]:
    """The inactive exact-bound share over all BO rows beside the lead that prompted the analysis.

    A disagreement is a finding and not an error, so `passed` stays empty.
    """
    runs: dict[str, dict[int, list[tuple[float, int]]]] = {}
    for row in per_run:
        if row["group"] == "inactive" and row["band"] == 0.0:
            runs.setdefault(row["method"], {}).setdefault(row["seed"], []).append(
                (row["share"], row["n_iterations"]))
    table = []
    for method, by_seed in runs.items():
        shares = [float(np.average([s for s, _ in bins], weights=[n for _, n in bins]))
                  for bins in by_seed.values()]
        table.append(_check("lead_inactive_exact_share", f"{scope}/{method}", float(np.median(shares)),
                            LEAD[method], "", None, f"median over {len(shares)} seeds, all BO rows; "
                            "expected is the laptop lead, and a disagreement is a finding"))
    return table


# --- the subcommands ---


def run_tables(
    root: Path, out: Path, repo: Path, scope: str, *, smoke: bool = False,
    labels: Labels = common.labels_for, grid: Grid = Grid(),
) -> int:
    """Every table but the information gain for `scope`, a synthetic family or a Bencher task.

    `labels(run, repo)` gives the maximizer and the interaction pairs of a synthetic run's objective.
    Returns the number of runs the tables rest on.
    """
    common.guard_out(out, root)
    bench = scope in common.BENCH_TASKS
    methods = BENCH_METHODS if bench else METHODS
    seeds = range(N_BENCH_SEEDS if bench else N_SEEDS)
    if smoke:
        methods, seeds = SMOKE_METHODS, (0,)

    def write(name: str, rows: list[dict]) -> None:
        write_table(Path(out) / "parts" / f"{name}__{scope}.csv", rows)

    inventory, runs = load_runs(root, scope, methods, seeds)
    priors = cell_priors(runs, refuse_other_priors(inventory, runs))
    if bench:
        # The split comes from the dsp_map runs, so it is taken again if one of them turns out damaged.
        failed: dict[Path, str] = {}
        while True:
            usable = [run for run in runs if run.dir not in failed]
            dominant, table = dominant_split(usable, scope, min_seeds=1 if smoke else 3)
            cases, rows, new = compute_runs(usable, lambda run: bench_case(run, dominant), priors, grid)
            failed |= new
            if not any(run.method == "dsp_map" for run in usable if run.dir in new):
                break
        write("dominant", table)
    else:
        cases, rows, failed = compute_runs(
            runs, lambda run: synthetic_case(run, repo, labels), priors, grid)
    for row, run in zip([row for row in inventory if row["complete"]], runs, strict=True):
        if run.dir in failed:
            row.update(complete=0, reason=failed[run.dir])
    write("inventory", inventory)

    per_run = boundary_per_run(rows["boundary"], grid.bins)
    write("boundary_by_t", boundary_by_t(rows["boundary"]))
    write("boundary_per_run", per_run)
    write("inheritance_by_bin", boundary.summarize(
        rows["inheritance"], by=("family", "method", "group", "t_bin"), bins=grid.bins))
    tours = rows["otsd"]
    write("otsd_by_t", otsd_by_t(cases, tours, grid))
    write("sampler_per_fit", rows["sampler"])
    write("sampler_by_bin", sampler.sampler_summary(rows["sampler"], *grid.sampler_bins))
    if not bench:
        write("faces_by_t", faces_by_t(rows["faces"]))
        write("regret", regret(cases, rows["regret"], grid))
    write("trajectory_by_t", trajectory_by_t(rows["trajectory"]))
    write("contraction_by_t", contraction_by_t(rows["contraction"]))
    write("contraction_by_t_okfits", contraction_by_t(rows["contraction_okfits"]))

    exact, norm = sobol_checks(cases, tours, scope)
    checks = [failed_check(failed, scope), exact, shared_design_check(tours, scope, grid), norm,
              *native_median_checks(cases, scope, grid)]
    if scope == "aligned10":
        checks += incumbent_checks(cases)
    if scope in LEAD_FAMILIES:
        checks += lead_checks(per_run, scope)
    write("crosschecks", checks)
    return len(cases)


def kernel_diag_check(run: common.Run | None, scope: str, t: int) -> dict:
    """The diagonal of `infogain.kernel_matrix` is the model code's own, for the first draw at t."""
    draws = None if run is None else common.load_draws(run, t)
    if draws is None:
        return _check("kernel_diag_matches", scope, "", 0, 1e-10, None, "no draws of a cell at t")
    import jax.numpy as jnp
    from infogain import kernel_matrix
    from sagp.gp import cell_kernel_diag

    X = run.X[:t]
    diag = cell_kernel_diag(tuple(run.method.split("-")), jnp.asarray(X),
                            {site: jnp.asarray(values[0]) for site, values in draws.items()})
    K = kernel_matrix(run.method, X, draws, 0, None)
    error = float(np.abs(np.diag(K) - np.asarray(diag)).max())
    return _check("kernel_diag_matches", f"{scope}/{run.method}/seed{run.seed:02d}/t{t}", error, 0,
                  1e-10, _within(error, 0, 1e-10), "largest absolute error over the points")


def run_infogain(
    root: Path, out: Path, family: str, *, smoke: bool = False, grid: Grid = Grid()
) -> int:
    """The information gain of the fits of a synthetic family's six model methods.

    A fit whose matrix is indefinite to rounding is left out, and so is a run that raises anything
    else, for one because a sample file is damaged; two cross-checks name them. Returns the number of runs
    that were read.
    """
    common.guard_out(out, root)
    import infogain  # loads jax and torch

    methods, seeds, ts = MODEL_METHODS, range(N_SEEDS), grid.ts
    if smoke:
        methods, seeds, ts = SMOKE_INFOGAIN_METHODS, (0,), grid.smoke_ts
    _, runs = load_runs(root, family, methods, seeds)
    fits, indefinite, failed = [], [], {}
    for run in runs:
        own = []
        try:
            read_files(run)
            for t in ts:
                try:
                    own += infogain.fit_rows(infogain.infogain_rows(run, ts=(t,)))
                except np.linalg.LinAlgError:
                    indefinite.append(f"{run.method}/seed{run.seed:02d}/t{t}")
        except Exception as error:
            failed[run.dir] = _failure(run, error)
            continue
        fits += own
        print(f"infogain: {family}/{run.method}/seed{run.seed:02d} done", flush=True)

    def by_t(rows: list[dict]) -> list[dict]:
        return hyper.summarize(
            rows, by=("family", "method", "t"),
            quantities=("ratio", "ig", "ceiling", "offdiag_sd_over_mean_diag", "share_fits_ok"))

    parts = Path(out) / "parts"
    write_table(parts / f"infogain_per_fit__{family}.csv", fits)
    write_table(parts / f"infogain_by_t__{family}.csv", by_t(fits))
    write_table(parts / f"infogain_by_t_okfits__{family}.csv",
                by_t([row for row in fits if row["share_fits_ok"] == 1.0]))
    first = next((run for run in runs if run.method in common.CELL_DIRS and run.dir not in failed), None)
    # A name of its own: `tables` writes the family's other checks, possibly at the same time.
    write_table(parts / f"crosschecks__{family}__infogain.csv", [
        failed_check(failed, family), kernel_diag_check(first, family, grid.check_t),
        _check("infogain_linalg_failures", family, len(indefinite), 0, 0, not indefinite,
               " ".join(indefinite))])
    return len(runs) - len(failed)


# --- merge ---


def diagnostics_checks(all_fits: list[dict]) -> list[dict]:
    """`sampler_all_fits` against `DIAGNOSTICS`, if both cells have all the fits the thesis pools."""
    by_method = {row["method"]: row for row in all_fits}
    n_fits = {method: by_method[method]["n_fits"] if method in by_method else 0 for method in DIAGNOSTICS}
    complete = all(n == N_CELL_FITS for n in n_fits.values())
    table = []
    for method, columns in DIAGNOSTICS.items():
        for column, expected in columns.items():
            value = by_method[method][column] if method in by_method else ""
            tolerance = DIAGNOSTICS_TOLERANCE[column]
            table.append(_check("diagnostics_table", f"{method}/{column}", value, expected, tolerance,
                                _within(value, expected, tolerance) if complete else None,
                                f"{n_fits[method]} fits; judged if both cells have {N_CELL_FITS}"))
    return table


def final_regret_table(repo: Path) -> dict[tuple[str, str], float]:
    """The thesis's median final regrets by (family, method), from the file's own header.

    The columns under "half-Cauchy" are the four cells and those under "reference" the references; the
    R2-D2 cells are other runs and are left out.
    """
    def cells(line: str) -> list[str]:
        plain = re.sub(r"\\(?:textbf|SOcode)\{([^}]*)\}", r"\1", line.strip().removesuffix(r"\\"))
        return [cell.strip().replace(r"\_", "_") for cell in plain.split("&")]

    lines = (Path(repo) / FINAL_REGRET).read_text().splitlines()
    blocks: list[str] = []
    for cell in cells(next(line for line in lines if line.startswith("objective &"))):
        spanning = re.fullmatch(r"\\multicolumn\{(\d+)\}\{c\}\{(.*)\}", cell)
        blocks += [spanning[2]] * int(spanning[1]) if spanning else [""]
    names = cells(next(line for line in lines if line.startswith("family &")))
    long_names = {short: method for method, short in common.SHORT.items()}
    methods = [long_names[name] if block == "half-Cauchy" else name if block == "reference" else None
               for block, name in zip(blocks, names, strict=True)]
    table = {}
    for line in lines:
        family, *values = cells(line)
        if family in common.FAMILIES:
            table.update({(family, method): float(value) for method, value
                          in zip(methods[1:], values, strict=True) if method is not None})
    return table


def final_regret_checks(rows: list[dict], repo: Path) -> list[dict]:
    """`median_regret` on the two aligned families against the thesis's table of final regrets.

    The table prints four decimals, so the median is rounded to four before it is compared.
    """
    check, tolerance = "final_regret_table", 5e-3
    try:
        thesis = final_regret_table(repo)
    except Exception as error:  # whatever is wrong with the file, the merged tables are written
        return [_check(check, "", "", "", tolerance, None,
                       f"{FINAL_REGRET} not read: {type(error).__name__}: {error}")]
    cells: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        if row["family"] in ("aligned3", "aligned10") and row.get("median_regret", "") != "":
            cells.setdefault((row["family"], row["method"]), []).append(row["median_regret"])
    table = []
    for key in (key for key in cells if key in thesis):
        value, expected, n_seeds = round(cells[key][0], 4), thesis[key], len(cells[key])
        passed = _within(value, expected, tolerance * expected) if n_seeds == N_SEEDS else None
        table.append(_check(check, "/".join(key), value, expected, f"{tolerance} relative", passed,
                            f"median over {n_seeds} of {N_SEEDS} seeds, to four decimals"))
    return table or [_check(check, "", "", "", tolerance, None,
                            "no method of an aligned family is in both tables")]


def inventory_checks(rows: list[dict]) -> list[dict]:
    """The numbers of complete runs, judged only where the inventory covers the whole campaign."""
    table = []
    for scope, names, expected in (
        ("synthetic", common.FAMILIES, len(common.FAMILIES) * len(METHODS) * N_SEEDS),
        ("bencher", common.BENCH_TASKS, len(common.BENCH_TASKS) * len(BENCH_METHODS) * N_BENCH_SEEDS),
    ):
        own = [row for row in rows if row["family"] in names]
        complete, covered = sum(row["complete"] for row in own), sum(row["expected"] for row in own)
        table.append(_check("inventory_complete", scope, complete, expected, 0,
                            complete == expected if covered == expected else None,
                            f"{complete} complete of the {covered} runs this merge covers"))
    return table


def _part_order(path: Path) -> tuple[str, int, str]:
    name, scope, *rest = path.stem.split("__")
    return name, SCOPES.index(scope), "".join(rest)


def run_merge(out: Path, repo: Path, *, runs: Iterable[Path]) -> None:
    """Concatenate the parts into `tables/`, and add what needs all families.

    `merge` reads no run: `runs` are the roots that `out` must not lie in, at least one.
    """
    if not (runs := tuple(runs)):
        raise ValueError("--runs must name the roots of the stored runs, which --out is checked against")
    common.guard_out(out, *runs)
    paths = sorted((Path(out) / "parts").glob("*__*.csv"), key=_part_order)
    if not paths:
        raise FileNotFoundError(f"no parts in {out}/parts: run `tables` first")
    tables: dict[str, list[dict]] = {}
    for path in paths:
        tables.setdefault(path.stem.split("__")[0], []).extend(_read_table(path))

    def typed(name: str) -> list[dict]:
        return [_typed(row) for row in tables.get(name, [])]

    fits = [row for row in typed("sampler_per_fit") if row["family"] in common.FAMILIES]
    all_fits, regrets = sampler.all_fits_summary(fits), typed("regret")
    tables["sampler_all_fits"] = all_fits
    tables["size_contrast"] = complexity.size_contrast(regrets)
    tables["crosschecks"] = [
        *tables.get("crosschecks", []),
        *diagnostics_checks(all_fits),
        *final_regret_checks(regrets, repo),
        *inventory_checks(typed("inventory"))]
    tables["notes"] = [{"table": name, "note": NOTES[name]} for name in tables if tables[name]]

    folder = Path(out) / "tables"
    for name, rows in tables.items():
        write_table(folder / f"{name}.csv", rows)
    pointer = folder / "r2d2_pointer.json"
    try:
        pointer.write_text(json.dumps(sampler.r2d2_pointer(repo), indent=2) + "\n")
    except FileNotFoundError as error:
        pointer.unlink(missing_ok=True)
        print(f"{pointer.name}: not written, {error} is missing", flush=True)


def main(
    argv: list[str] | None = None, *, labels: Labels = common.labels_for, grid: Grid = Grid()
) -> int:
    parser = argparse.ArgumentParser(description="The exploratory Tier A tables of the stored runs.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("tables", "infogain", "merge"):
        command = commands.add_parser(name)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--repo", type=Path, required=True, help="the repository root")
        if name == "merge":
            command.add_argument("--runs", type=Path, nargs="+", action="extend", required=True,
                                 help="every root of stored runs, which --out must not lie in")
            continue
        command.add_argument("--runs", type=Path, required=True, help="the root of the stored runs")
        command.add_argument("--smoke", action="store_true", help="a few methods, seed 0 only")
        scope = command.add_mutually_exclusive_group(required=True)
        scope.add_argument("--family", choices=common.FAMILIES, dest="scope")
        if name == "tables":
            scope.add_argument("--bench-task", choices=common.BENCH_TASKS, dest="scope")
    args = parser.parse_args(argv)

    if args.command == "merge":
        run_merge(args.out, args.repo, runs=args.runs)
        return 0
    if args.command == "tables":
        n_used = run_tables(args.runs, args.out, args.repo, args.scope, smoke=args.smoke, labels=labels,
                            grid=grid)
    else:
        n_used = run_infogain(args.runs, args.out, args.scope, smoke=args.smoke, grid=grid)
    if not n_used:
        print(f"{args.scope}: no run under {args.runs} could be used", file=sys.stderr)
    return int(n_used == 0)


if __name__ == "__main__":
    sys.exit(main())
