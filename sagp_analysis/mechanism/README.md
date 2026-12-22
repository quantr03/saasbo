# Mechanism analyses (exploratory)

Analyses of the stored BO runs that ask whether the mechanisms described in Section 4.9 of the thesis
show up in them. They are exploratory: none belongs to the preregistered questions SQ1 to SQ3. The plan
is `docs/superpowers/plans/2026-12-22-mechanism-analyses.md`.

**The run directories are read-only.** Every command takes `--runs` and `--out` and refuses an `--out`
that is, or lies in, a runs root (`common.guard_out`). The inputs are the copies on Triton; the laptop's
`runs/` is not read.

## Modules

`kernel_dim.py`, `sobol_fits.py`, `ell_profile.py`, `acq_tables.py`, `figures.py` and `report.py` are
planned and do not exist yet.

| file | content |
|---|---|
| `common.py` | loaders with their consistency checks, run inventory, coordinate groups, bootstrap over seeds |
| `fixture.py` | a small runs tree with known answers, stated in its docstring |
| `boundary.py` | share of queries at the bounds, inheritance from earlier points, faces visited |
| `otsd.py` | exploration, as the observation traveling salesman distance |
| `sampler.py` | state of the NUTS chains, and a pointer to the R2-D2 comparison |
| `complexity.py` | regret against the number of active coordinates and against `oracle_S` |
| `hyper.py`, `prior_draws.py` | hyperparameter trajectories, and the prior draws they are compared with |
| `infogain.py` | information gain against its ceiling |
| `kernel_dim.py` | off-diagonal kernel values against the dimension |
| `sobol_fits.py`, `ell_profile.py` | fits on Sobol designs, and likelihood profiles |
| `acq_tables.py` | tables from the acquisition replays of `experiments/acq_replay.py` |
| `figures.py` | every figure, from the tables only |
| `report.py` | `REPORT.md`, `verdicts.csv`, `summary.json` |

Table code uses numpy and the standard library. Outputs go to `out/<STAMP>/`.

## Tests

From the repository root, with the `saasbo` conda environment:

    python -m pytest -q sagp_analysis/mechanism -p no:cacheprovider

The tests read only the tree that `fixture.build` writes under pytest's temporary directory.
`sagp_analysis/` is not a package, so each test file puts the repository root and this directory on
`sys.path`.
