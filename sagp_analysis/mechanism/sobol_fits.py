"""Fits of the four cells on Sobol designs of growing size (exploratory, analysis C2 a).

    python sobol_fits.py --out OUT --family F --cell C [--seeds 0,1,...] [--ns 30,60,100,200] [--dry-run]
                         [--retry-errors]

Tests the claim UD-ell away from the BO trajectory: the same cells and the same sampler as in the BO loop, but
on data that no acquisition chose. Each fit is one call of `experiments.identify.identify` with the settings
the loop passes for a cell's run. It is exploratory, outside the preregistered SQ1 to SQ3, and reads no
stored run. The full campaign is two families, four cells, ten seeds and four sizes: 320 fits.

A fit writes `OUT/<family>/<cell>/seed##/n###.npz`: the draws it kept under their site names, its data `X`
(n, D) and standardized `z` (n,), and its numerical diagnostics as `diag_*`. Then it adds its row to `fits.csv`
beside it. A fit with both is skipped, so the same command resumes. One process at a time may write a seed's
directory, and one that holds a stored run, whose layout is the same, is refused.

A fit that raises does not stop the others, but the exit code is then 1. It leaves a row with the status `error`
and no npz. Its seed follows from (seed, n), so it would raise again: a later call skips it, unless
`--retry-errors` is given, as after a failure of the node.
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import traceback
from pathlib import Path

import jax
import numpy as np

HERE = Path(__file__).resolve().parent
for path in (str(HERE), str(HERE.parents[1])):
    if path not in sys.path:
        sys.path.insert(0, path)

import common  # noqa: E402
import tier_a  # noqa: E402
from experiments.identify import identify  # noqa: E402
from experiments.runlog import RunConfig, _git_provenance  # noqa: E402
from sagp.bo import initial_design  # noqa: E402
from sagp.diagnostics import Diagnostics  # noqa: E402
from sagp.gp import standardize  # noqa: E402
from synthobj.families import make_family, noise_rng  # noqa: E402

FAMILIES = ("aligned3", "decoupled")
SEEDS = tuple(range(10))
NS = (30, 60, 100, 200)
D = 100
SOBOL_N = 64  # of the Sobol-index readout that `identify` always computes and nothing here reads
# What `experiments.run_bo.surrogate_for` passes to `fit`. The stored cell runs left all five at the
# defaults of `RunConfig`.
FIT_SETTINGS = {name: getattr(RunConfig, name)
                for name in ("alpha", "fixed_noise", "nuts", "thresholds", "ell_prior")}
DIAGNOSTICS = tuple(f"diag_{field.name}" for field in dataclasses.fields(Diagnostics))
TEXT_OR_FLAG = ("diag_passed", "diag_reason")  # in the row only
RECORDED = ("status", "status_reason", "nuts_attempts", *DIAGNOSTICS, "wall_s")
ERROR = "error"  # the status of a fit that raised, beside `sagp`'s `ok` and `excluded`


def seed_dir(out: Path, family: str, cell: str, seed: int) -> Path:
    return Path(out) / family / cell / f"seed{seed:02d}"


def npz_path(fit_dir: Path, n: int) -> Path:
    return Path(fit_dir) / f"n{n:03d}.npz"


def read_rows(fit_dir: Path) -> dict[int, dict[str, str]]:
    """The rows of a seed's `fits.csv` by n, without a torn one and without one whose npz should exist and does
    not. The rows of fits that raised are among them."""
    table = Path(fit_dir) / "fits.csv"
    rows = tier_a._read_table(table) if table.exists() else []
    return {int(row["n"]): row for row in rows if None not in row.values()
            and (row["status"] == ERROR or npz_path(fit_dir, int(row["n"])).exists())}


def read_fits(fit_dir: Path) -> dict[int, dict[str, str]]:
    """Those of `read_rows` that have draws."""
    return {n: row for n, row in read_rows(fit_dir).items() if row["status"] != ERROR}


def refuse_stored_run(fit_dir: Path) -> None:
    for name in ("manifest.json", "checkpoint.npz"):
        if (Path(fit_dir) / name).exists():
            raise ValueError(f"{fit_dir} holds the {name} of a stored run, which is only read: choose another --out")


def design(objective, n: int, seed: int) -> tuple[np.ndarray, np.ndarray, float, float]:
    """The data `identify` fits, which it does not return: X, z, and the mean and sd that made z."""
    X = initial_design(objective.D, n, seed)
    return X, *standardize(objective.observe(X, noise_rng(seed, run=0)))


def write_row(fit_dir: Path, row: dict) -> None:
    """Add a row to `fits.csv`, or replace the one of the same n. The file is written whole and moved there."""
    rows = {**read_rows(fit_dir), row["n"]: row}
    fit_dir.mkdir(parents=True, exist_ok=True)
    common.write_csv(fit_dir / "fits.csv.tmp", [rows[n] for n in sorted(rows)])
    os.replace(fit_dir / "fits.csv.tmp", fit_dir / "fits.csv")


def run_fit(fit_dir: Path, family: str, cell: str, seed: int, n: int) -> dict:
    """One fit: writes its npz and returns the columns of its row that describe the fit."""
    objective = make_family(family, seed, D=D)
    record = identify(objective, tuple(cell.split("-")), n, seed, sobol_n=SOBOL_N, **FIT_SETTINGS)
    X, z, y_mean, y_std = design(objective, n, seed)
    if (y_mean, y_std) != (record["y_mean"], record["y_std"]):
        raise ValueError(f"the rebuilt data are not those of the fit: mean and sd {y_mean}, {y_std} against "
                         f"{record['y_mean']}, {record['y_std']}")
    fit_dir.mkdir(parents=True, exist_ok=True)
    target = npz_path(fit_dir, n)
    np.savez_compressed(target.with_suffix(".tmp.npz"), X=X, z=z, **record["samples"],
                        **{name: record[name] for name in DIAGNOSTICS if name not in TEXT_OR_FLAG})
    os.replace(target.with_suffix(".tmp.npz"), target)
    return {name: record[name] for name in RECORDED}


def _ints(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split(","))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exploratory fits of one cell on Sobol designs.")
    parser.add_argument("--out", type=Path, required=True, help="the root of the fit records")
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--cell", choices=common.CELL_DIRS, required=True)
    parser.add_argument("--seeds", type=_ints, default=SEEDS, help="comma-separated, default 0 to 9")
    parser.add_argument("--ns", type=_ints, default=NS, help="comma-separated, default 30,60,100,200")
    parser.add_argument("--dry-run", action="store_true", help="list the fits that are left to run")
    parser.add_argument("--retry-errors", action="store_true", help="run the fits that raised earlier again")
    args = parser.parse_args(argv)
    code_commit = _git_provenance()["commit"][:9]
    fit_dirs = {seed: seed_dir(args.out, args.family, args.cell, seed) for seed in args.seeds}
    for fit_dir in fit_dirs.values():
        refuse_stored_run(fit_dir)
    done = {(seed, n): row for seed, fit_dir in fit_dirs.items() for n, row in read_rows(fit_dir).items()
            if n in args.ns and not (args.retry_errors and row["status"] == ERROR)}
    if raised := sum(row["status"] == ERROR for row in done.values()):
        print(f"{raised} fits raised earlier and are skipped; --retry-errors runs them again")
    if others := [row["code_commit"] for row in done.values() if row["code_commit"] != code_commit]:
        print(f"{len(others)} complete rows from another code_commit are kept: {', '.join(sorted(set(others)))}")
    left = [(seed, n) for seed in args.seeds for n in args.ns if (seed, n) not in done]
    failed = 0
    for seed, n in left:
        name = f"{args.family}/{args.cell}/seed{seed:02d} n={n}"
        if args.dry_run:
            print(name)
            continue
        try:
            recorded = run_fit(fit_dirs[seed], args.family, args.cell, seed, n)
            print(f"{name}: done", flush=True)
        except Exception as error:  # the other fits do not depend on this one
            failed += 1
            recorded = {**dict.fromkeys(RECORDED, ""), "status": ERROR,
                        "status_reason": f"exception: {type(error).__name__}: {error}"}
            print(f"{name}: failed\n{traceback.format_exc()}", flush=True)
        write_row(fit_dirs[seed], {
            "family": args.family, "cell": args.cell, "seed": seed, "n": n, **recorded,
            "device": jax.devices()[0].device_kind, "code_commit": code_commit})
    print(f"{len(left)} fits" + (f", {failed} failed" if failed else ""), flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
