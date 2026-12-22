"""Fits of the four cells on Sobol designs of growing size (exploratory, analysis C2 a).

    python sobol_fits.py --out OUT --family F --cell C [--seeds 0,1,...] [--ns 30,60,100,200] [--dry-run]

Tests the claim UD-ell away from the BO trajectory: the same cells and the same sampler as in the BO loop, but
on data that no acquisition chose. Each fit is one call of `experiments.identify.identify` with the settings
the loop passes for a cell's run. It is exploratory, outside the preregistered SQ1 to SQ3, and reads no
stored run. The full campaign is two families, four cells, ten seeds and four sizes: 320 fits.

A fit writes `OUT/<family>/<cell>/seed##/n###.npz`: the draws it kept under their site names, its data `X`
(n, D) and standardized `z` (n,), and its numerical diagnostics as `diag_*`. Then it adds its row to `fits.csv`
beside it. A fit with both is skipped, so the same command resumes. One process at a time may write a seed's
directory. A fit that raises is reported and does not stop the others; the exit code is then 1.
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


def seed_dir(out: Path, family: str, cell: str, seed: int) -> Path:
    return Path(out) / family / cell / f"seed{seed:02d}"


def npz_path(fit_dir: Path, n: int) -> Path:
    return Path(fit_dir) / f"n{n:03d}.npz"


def read_fits(fit_dir: Path) -> dict[int, dict[str, str]]:
    """The rows of a seed's `fits.csv` by n, without a torn one and without one whose npz is absent."""
    table = Path(fit_dir) / "fits.csv"
    rows = tier_a._read_table(table) if table.exists() else []
    return {int(row["n"]): row for row in rows
            if None not in row.values() and npz_path(fit_dir, int(row["n"])).exists()}


def design(objective, n: int, seed: int) -> tuple[np.ndarray, np.ndarray, float, float]:
    """The data `identify` fits, which it does not return: X, z, and the mean and sd that made z."""
    X = initial_design(objective.D, n, seed)
    return X, *standardize(objective.observe(X, noise_rng(seed, run=0)))


def run_fit(out: Path, family: str, cell: str, seed: int, n: int) -> None:
    """One fit: the npz, then the row, each written beside its place and moved there."""
    objective = make_family(family, seed, D=D)
    record = identify(objective, tuple(cell.split("-")), n, seed, sobol_n=SOBOL_N, **FIT_SETTINGS)
    X, z, y_mean, y_std = design(objective, n, seed)
    if (y_mean, y_std) != (record["y_mean"], record["y_std"]):
        raise ValueError(f"the rebuilt data are not those of the fit: mean and sd {y_mean}, {y_std} against "
                         f"{record['y_mean']}, {record['y_std']}")
    fit_dir = seed_dir(out, family, cell, seed)
    fit_dir.mkdir(parents=True, exist_ok=True)
    target = npz_path(fit_dir, n)
    np.savez_compressed(target.with_suffix(".tmp.npz"), X=X, z=z, **record["samples"],
                        **{name: record[name] for name in DIAGNOSTICS if name not in TEXT_OR_FLAG})
    os.replace(target.with_suffix(".tmp.npz"), target)
    row = {"family": family, "cell": cell, "seed": seed, "n": n,
           **{name: record[name] for name in ("status", "status_reason", "nuts_attempts", *DIAGNOSTICS,
                                              "wall_s")},
           "device": jax.devices()[0].device_kind, "code_commit": _git_provenance()["commit"][:9]}
    rows = {**read_fits(fit_dir), n: row}
    common.write_csv(fit_dir / "fits.csv.tmp", [rows[key] for key in sorted(rows)])
    os.replace(fit_dir / "fits.csv.tmp", fit_dir / "fits.csv")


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
    args = parser.parse_args(argv)
    left = [(seed, n) for seed in args.seeds for n in args.ns
            if n not in read_fits(seed_dir(args.out, args.family, args.cell, seed))]
    failed = 0
    for seed, n in left:
        name = f"{args.family}/{args.cell}/seed{seed:02d} n={n}"
        if args.dry_run:
            print(name)
            continue
        try:
            run_fit(args.out, args.family, args.cell, seed, n)
            print(f"{name}: done", flush=True)
        except Exception:  # the other fits do not depend on this one
            failed += 1
            print(f"{name}: failed\n{traceback.format_exc()}", flush=True)
    print(f"{len(left)} fits" + (f", {failed} failed" if failed else ""), flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
