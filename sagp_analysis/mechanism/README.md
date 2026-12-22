# Mechanism analyses (exploratory)

Analyses of the stored BO runs that ask whether the mechanisms described in Section 4.9 of the thesis
show up in them. They are exploratory: none belongs to the preregistered questions SQ1 to SQ3. The plan
is `docs/superpowers/plans/2026-12-22-mechanism-analyses.md`.

**The run directories are read-only.** `tier_a.py`, `acq_tables.py` and `experiments/acq_replay.py` read
them: they take `--runs` and refuse an `--out` that is, or lies in, that root. The other commands take no
`--runs` and read no stored run. Of these, `ell_profile.py` refuses an `--out` inside its `--fits`,
`sobol_fits.py` refuses a directory that holds a stored run, and `kernel_dim.py`, `report.py` and
`figures.py` check nothing and write where they are told. The Slurm scripts refuse an `OUT` inside a
checkout that holds runs. The inputs are the copies on Triton; the laptop's `runs/` is not read.

## Modules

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
| `tier_a.py` | the command line that runs the modules above over the stored runs and writes the tables |
| `kernel_dim.py` | the kernel matrix and the hyperparameter gradient against the dimension, offline |
| `sobol_fits.py` | new fits of the four cells on Sobol designs of growing size |
| `ell_profile.py` | the lengthscales of those fits against their prior, and profiles of the density along one |
| `acq_tables.py` | tables from the acquisition replays of `experiments/acq_replay.py` |
| `figures.py` | every figure, from the tables only |
| `report.py` | `REPORT.md`, `verdicts.csv`, `summary.json` |

Table code uses numpy, scipy and the standard library; `prior_draws.py`, `infogain.py`,
`kernel_dim.py`, `sobol_fits.py` and `ell_profile.py` also load `sagp`, and with it jax and torch. Outputs go to `out/<STAMP>/`.

## The Tier A tables

    python sagp_analysis/mechanism/tier_a.py tables   --runs R --out O --repo P (--family F | --bench-task T) [--smoke]
    python sagp_analysis/mechanism/tier_a.py infogain --runs R --out O --repo P  --family F                   [--smoke]
    python sagp_analysis/mechanism/tier_a.py merge    --runs R [R ...] --out O --repo P

- `tables` writes every table but the information gain for one objective family or Bencher task, to
  `O/parts/<table>__<family or task>.csv`. `infogain` does the same for the information gain, whose
  checks go to `crosschecks__<family>__infogain.csv`, so the two may run at the same time.
- `merge` concatenates the parts into `O/tables/<table>.csv` and adds `sampler_all_fits`,
  `size_contrast`, `r2d2_pointer.json` and the checks that need all families. It reads no run, but needs
  `--runs` with every root of stored runs, against which `O` is checked.
- `--smoke` takes seed 0 of `additive-amplitude`, `sobol` and `dsp_map`, and for `infogain` of
  `additive-amplitude` and `product-amplitude` at t = 20, 100 and 199. `--repo` is the repository root.

`tables/notes.csv` says what each table holds and how far it can be read (`NOTES` in `tier_a.py`). Five
points matter throughout:

- The dominant/secondary split of a Bencher task is defined from where the best points of `dsp_map` sit
  on the border. A boundary share split that way is circular, and is shown only beside the unsplit
  share, group `all`.
- The local scales are compared with their prior only on groups that were not defined from the same
  draws. On `model_active` and `model_inactive` the contraction covers `kernel_ell` alone, so the
  lengthscale cells have no contraction there.
- `contraction_by_t_okfits` and `infogain_by_t_okfits` repeat those tables on the fits that passed the
  convergence check. On the synthetic families the amplitude cells pass in none of their fits, so
  they have no rows there.
- A table that would have no rows is not written. A run that is absent or unfinished, or of which any
  file that a job reads is damaged, is left out of all of that job's tables. `tables` and `infogain`
  first read the same files of a run in full, every sample file and `coords.csv` included, so both leave
  out the same runs. `inventory` gives the reason, and the check `runs_failed`, one row per job, counts
  those whose damage shows only after the first checks on loading.
- A cell's run whose prior settings differ from those of `prior_draws.py` is left out of the contraction
  only, and its row in `inventory` says so.

A cross-check never stops a job, but `tables` and `infogain` exit 1 if they could use no run at all. In
`crosschecks`, `passed` is 1, 0, or empty where the check does not apply, for example because the merge does
not cover all families.

## The Tier B tables

    python sagp_analysis/mechanism/acq_tables.py --replays R --runs RUNS --repo P --out O [--subset]

reads the records that `experiments/acq_replay.py` wrote under `R`, and the replayed runs under `RUNS`
for their coordinate groups and relevance. `O` may lie in neither. It adds to `O/tables/`:

- `acq_per_replay`, one row per replayed iteration, with the commit that replayed it.
- `acq_by_group`, what the optimizer did per coordinate group: how far and how often it moved a
  coordinate, how often onto a bound, and the size of the gradient. The docstring of `acq_tables.py`
  defines every quantity. Rows with `t = all` hold a run's mean over its replayed iterations, and the
  claims AQ-flat and AQ-act read those.
- `acq_by_group_reproduced`, the same over the replays that returned the stored query.
- `acq_missing`, the replays that should exist and do not, by run; absent if there is none.
- `crosschecks_acq` and `notes_acq`, which `report.py` reads beside `crosschecks` and `notes`. They are
  files of their own because `tier_a.py merge` rewrites those two.

A replay is one draw of the optimizer's randomness on the draws the loop used. It is not the stored query
unless `reproduced`. `reproduced_any` says that some restart ended at the stored query, which happens
without `reproduced` where restarts tie in coordinates the model is flat in, above all for `oracle_S`.
The check `replays_found` expects every iteration to be replayed of every run of the campaign under `RUNS`,
except those whose fit raised, and fails if one has no record. `--subset` leaves it unjudged, for a smoke
run of the replays. A record of another configuration
than the run's stops the command.

## The Tier C1 tables

    python sagp_analysis/mechanism/kernel_dim.py rows  --out O --cell C [--smoke]
    python sagp_analysis/mechanism/kernel_dim.py merge --out O

compute how the kernel matrix and the gradient of the potential change as D grows from 10 to 1000. No
stored run is read. `rows` takes one cell and writes `O/parts_kernel_dim/kernel_dim__C.csv`, a directory
that `tier_a.py merge` does not read; `--smoke` takes D = 10 and 100, n = 20 and 100 and one repetition.
`merge` writes to `O/tables/`, from the parts that exist:

- `kernel_dim`, one row per setting of the hyperparameters: `dense`, `sparse` and `prior`. The docstring
  of `kernel_dim.py` gives the values of every cell. They are set or drawn from the prior, never fitted.
- `kernel_dim_by_D`, medians and intervals over the ten repetitions, each an objective and its design.
  The claim HP-K quotes it, and its rule does not read it.
- `crosschecks_kernel_dim` and `notes_kernel_dim`. The check of the prior draws against the stored fits
  needs `O/tables/infogain_per_fit.csv`, so `O` is the output of the Tier A jobs.

Both tables hold two gradients per site: `grad_lik_*` of the marginal likelihood alone, which the heatmap
shows, and `grad_abs_mean__*` and `grad_share_below_1e-12__*` of the whole potential. The latter includes the
prior, whose part does not vanish as D grows.

## The Tier C2 tables

    python sagp_analysis/mechanism/sobol_fits.py  --out FITS --family F --cell C [--seeds 0,1,...] [--ns 30,60,100,200] [--dry-run] [--retry-errors]
    python sagp_analysis/mechanism/ell_profile.py --fits FITS --out O [--subset]

test the claim UD-ell away from the BO runs. No stored run is read. `sobol_fits.py` runs NUTS, with the
settings of the BO loop, on Sobol designs of `aligned3` and `decoupled`: 320 fits in full. It writes
`FITS/<family>/<cell>/seed##/n###.npz` and one row per fit in `fits.csv` beside it, and skips a fit that has
both. A fit that raises leaves a row with the status `error` and no npz, and is run again only with
`--retry-errors`; the check `fits_found` names it. A directory of a stored run is refused. `ell_profile.py` reads them and writes to `O/tables/`; `O` may not lie in `FITS`:

- `lengthscale_vs_n`, the draws of a group's lengthscales against their prior, by n. `within_contraction`
  leaves out the spread between the coordinates, which the pooled `contraction` includes. A fit keeps 16
  autocorrelated draws, so read the contrast between the groups.
- `profile`, the data fit, complexity penalty and log prior along the lengthscale of one active and one
  inactive coordinate, everything else fixed at one kept draw. The docstring of `ell_profile.py` says per cell
  what moves. `profile_flatness` has the ranges and `profile_flatness_summary` their medians over seeds.
- `crosschecks_sobol_fits` and `notes_sobol_fits`. The share of excluded fits is checked against Tier A's
  `sampler_per_fit.csv`, so `O` is the output of the Tier A jobs. `--subset` leaves the checks unjudged.

In these tables `share_fits_ok` is a column, the share of the seeds' fits that passed the convergence check.

## Tests

From the repository root, with the `saasbo` conda environment:

    python -m pytest -q sagp_analysis/mechanism -p no:cacheprovider

The tests read only the tree that `fixture.build` writes under pytest's temporary directory.
`test_scripts.py` runs the Slurm scripts there with every program stubbed, and submits nothing.
`sagp_analysis/` is not a package, so each test file puts the repository root and this directory on
`sys.path`.

## Verdicts, report, figures and jobs

`report.py` and `figures.py` now exist beside the driver, and read `O/tables/` alone:

    python sagp_analysis/mechanism/report.py --out O --repo P    # conda environment
    python sagp_analysis/mechanism/figures.py O                  # needs pandas and matplotlib

- `report.py` writes `O/verdicts.csv` (one row per claim of Section 4.9), `O/REPORT.md` and
  `O/summary.json`. Its docstring states every rule. They were fixed before the tables of the stored runs
  were made, with one exception that the docstring names, the comparator of AQ-act.
- `figures.py` writes `O/figures/<name>.png` and `.pdf`. A figure whose table is absent is skipped with a
  printed line, and the files an earlier call left of it are removed.

The jobs on Triton are `run_tierA.sbatch` (tables, by family and Bencher task), `run_infogain.sbatch`
(information gain, by family) and `run_figures.sbatch` (merge, report and figures, after the other two).
`run_acq_tables.sbatch` adds the Tier B tables to an existing stamp and repeats the report and the
figures, after the replays of `slurm/mech_acq_replay.sbatch`. `run_kernel_dim.sbatch` (by cell) and, after
it, `run_kernel_dim_figures.sbatch` do the same for the Tier C1 tables, and `slurm/mech_sobol_fits.sbatch`
(GPU, by family and cell) and, after it, `run_profile.sbatch` for the Tier C2 tables.
Chain the jobs that write into one stamp: each of the table jobs rewrites the report and all figures.
The head of each script gives its smoke and full submission lines. `REPO` and `STAMP` are required, and
`REPO` must not be the shared checkout. `out/.gitignore` keeps parts, logs and smoke runs out of git.

`test_figures.py` is skipped in the conda environment; run it with an interpreter that has pandas and
matplotlib.
