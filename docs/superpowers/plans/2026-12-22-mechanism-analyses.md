# Mechanism analyses for Section 4.9 (exploratory): Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

> **Status.** Approved by Quan on 2026-12-22, with the decisions of §5 taken the same day. Execution is authorized through the Tier A smoke jobs of Task 8; the full submissions wait for Quan. This file is the plan of record. It sits untracked in the main checkout; Task 0 copies it into the worktree and commits it there.

## Context

Section 4.9 of the thesis draft (`subsec:methods-problems`) states what is expected of the sparse additive surrogate (cell AA) on the four problems of Section 2.3: sample complexity, gradient collapse (in fitting and in acquisition optimization), under-determined hyperparameters, boundary over-exploration. Results tests none of these. A quick check on the laptop copy suggested that one expectation fails outright: inactive query coordinates sit at 0 or 1 in 75 to 96 % of cases in the sparse cells, where 4.9 says they are inherited from the starting point. This plan builds the diagnostics, in the style of Papenmeier et al. (2025), that test each expectation on the stored runs, and runs every one of them as a Slurm job on Triton. The outcome is a set of tables and figures, a verdict per claim, and a draft Results subsection that reports whichever way each verdict falls.

**Goal:** Test every expectation of Section 4.9 with a named diagnostic on the 560 stored synthetic runs and the 90 Bencher runs, computed on Triton from Triton's copy of the runs, and bring tables, figures and a verdict table back for a Results subsection.

**Architecture:** Tier A is read-only table code in `sagp_analysis/mechanism/` (numpy and the standard library only, so one interpreter runs every test). Tier B is one new study module, `experiments/acq_replay.py`, which rebuilds a run's model at iteration t from its saved draws and runs the unmodified BoTorch optimizer under record-only wrappers. Tier C is two offline computations on the cells' own kernels and `PyroModel`s. Code reaches Triton on its own branch in its own worktree; jobs read `$WRKDIR/saasbo/runs` and `$WRKDIR/saasbo-bencher/runs_bencher` and write only under the new worktree.

**Tech Stack:** unchanged. `/opt/anaconda3/envs/saasbo/bin/python` on the laptop and `$WRKDIR/.conda_envs/saasbo` on Triton (Python 3.11; jax 0.10.2, numpyro 0.21.0, botorch 0.18.1, torch 2.14.0, scipy 1.17.1, numpy 2.4.6; neither has pandas or matplotlib). Figures only: the existing analysis venv `$WRKDIR/sagp_analysis/2026-09-12-1428/venv` (numpy 1.26.4, pandas 2.3.3, matplotlib 3.10.6). Nothing is installed.

**Spec:** Quan's request of 2026-12-22, saved verbatim by Task 0 as `docs/superpowers/specs/2026-12-22-mechanism-analyses-brief.md`. Research: `Research Context/research direction/Design-brief.md` §2 and §4; thesis Sections 2.3 and 4.9 (`Quan_s_Thesis_Draft/thesistemplate.tex`, lines 1151-1458 and 2446-2479 on 2026-12-22); Papenmeier et al. 2025 (ICML) Figures 1-7, 9, 10, 12, 13, 19-21; Papenmeier et al. 2025 (UAI), Algorithm 1 and Eq. (2).

## Global Constraints

- **Exploratory.** None of this belongs to the preregistered SQ1-SQ3. Every table header, figure caption, `REPORT.md` and proposed thesis sentence says "exploratory"; no p-value is called confirmatory; no result here alters a preregistered conclusion.
- **Nothing differs between cells.** Every diagnostic runs through one code path with one set of constants for the four cells, `dsp_map`, `oracle_S` and `sobol` (where the method has the input). A per-cell exception is a plan change, asked of Quan.
- **Triton's copy is the source.** Inputs are `$WRKDIR/saasbo/runs` (560 runs), `$WRKDIR/saasbo/runs_r2d2` (pointer only) and `$WRKDIR/saasbo-bencher/runs_bencher` (90 runs). No script, test or figure reads `runs/` on the laptop; laptop tests use the fixture of Task 1.
- **Run directories are read-only.** Every CLI takes `--runs` and `--out`, resolves both, and exits non-zero if `--out` equals or lies inside any `--runs` root (the rule of `experiments/replay.py:219-221`). No job writes under `$WRKDIR/saasbo/` or `$WRKDIR/saasbo-bencher/`.
- **No branch switch in a shared checkout.** In `$WRKDIR/saasbo` and in the laptop's main checkout: never `checkout`, `switch`, `stash`, `reset`, `pull` or `add -A`. Allowed in `$WRKDIR/saasbo`: `git fetch origin` and `git worktree add` (neither moves its HEAD or its files). All work happens in the worktrees `../saasbo-mechanism` (laptop) and `$WRKDIR/saasbo-mechanism` (Triton), branch `feat/mechanism-analyses`, cut from `feat/botorch-saasbo` at c43299c85. `git branch --show-current` must print `feat/mechanism-analyses` immediately before any commit; stage by path only. Commit messages end with `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`.
- **Cluster.** Every sbatch states `#SBATCH --account=aalto_users`. CPU jobs name `--partition=batch-csl,batch-skl,batch-milan`; GPU jobs `--partition=gpu-h200-141g-short,gpu-h200-141g-m`. Each submitting task first repeats `sbatch --test-only` with the script's own header, because the associations changed once already. No `--tmp` on CPU partitions (10 MB node-local disk: `BadConstraints`). At least 2 CPUs per task and `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK` (a 1-CPU analysis job stalled in BLAS in October). GPU tasks follow `slurm/r2d2_replay.sbatch`: `--ntasks=1 --cpus-per-task=1`, `OMP_NUM_THREADS=1`, the `XLA_FLAGS` line, `TORCH_DISABLE_NATIVE_JIT=1`. Nothing computes on a login node except tests that run in seconds.
- **Steps that submit are marked `[SUBMITS TO TRITON]`.** Each job has a smoke step (one family, one cell, one seed, minutes) and a separate full step that starts only after the smoke output has been read and its checks recorded in the ledger.
- **Draws are draws.** AA and PA fail the convergence check in 100 % of their 14,400 fits each (AL 60 %, PL 51 %). Every draw-based quantity is described as "the draws the loop used", never as "the posterior", and every draw-based table carries `share_fits_ok`.
- **Seeds are the unit.** An objective (family, seed) is the independent unit: 10 per family, 5 per Bencher task. Iterations within a run and draws within a fit are never treated as independent replicates; intervals are bootstraps over seeds (2,000 resamples, seed 0).
- **Existing code is untouched.** No edit to `sagp/`, `synthobj/`, `experiments/run_bo.py`, `experiments/runlog.py`, `experiments/replay.py`. No new `RunConfig` field (it would move every stored `config_hash`). `tests/test_layering.py` stays green.
- **Not in this plan:** edits to `Quan_s_Thesis_Draft/thesistemplate.tex` or to `results_section*.tex`; new BO runs (Tier D was costed and dropped by Quan on 2026-12-22, §4).
- **Ledger.** `.superpowers/sdd/2026-12-22-mechanism-analyses/progress.md` in the laptop's main checkout (absolute path from the worktree), in the form of the R2-D2 ledger: one `Ruling Rn: ... Cost if wrong: ...` line per decision taken on Quan's behalf, job ids, measured wall times, cross-check results. Files, ledger, docstrings and commit messages are normal prose.
- **Test commands.** `PY=/opt/anaconda3/envs/saasbo/bin/python`; `MECH = $PY -m pytest -q sagp_analysis/mechanism` (target: under 30 s in total, no fit, no optimizer); `REPLAY = $PY -m pytest -q -m "not slow" tests/test_acq_replay.py`; unchanged `PART_A`, `PART_B`, `BIT` of the R2-D2 plan after Task 9. Tests over 10 s carry `@pytest.mark.slow`.

## Review Focus

The conditions the brief implies that no analysis exercises by itself, most likely first; each has its test in the owning task.

1. **An incomplete inventory read as complete.** `dsp_map` lacks `samples/t###.npz` for iterations whose fit fell back (179 of 180 files in `aligned3/dsp_map/seed00`); `sobol` has neither `samples/` nor `coords.csv`; `oracle_S` draws have |S| columns, not D; Bencher manifests carry `S = []` and `f_star = NaN`. Loaders return `None` for a missing file, every table carries `n_runs` and `n_missing`, and `inventory.csv` is compared with 560 and 90 (Task 1).
2. **A write into a run tree.** `--out` inside `--runs`, or a job started with `REPO` pointing at the shared checkout, must fail before anything is written (Task 1 test; every sbatch asserts `REPO != $WRKDIR/saasbo`).
3. **Exact-bound semantics lost in transit.** "At the boundary" is `x == 0.0` or `x == 1.0` on `checkpoint.npz`'s `X`, never on a rounded or re-parsed value; the `x_*` columns of `iterations.csv` serve only as a cross-check of the checkpoint (Task 1, Task 2).
4. **A circular split.** On Bencher the dominant/secondary split is defined from where the best points sit on the border, so a boundary share split that way is circular. It is reported only next to the unsplit share, and the true-S split is refused for a run whose manifest has an empty `S` (Task 1 test).
5. **Replay mistaken for the run.** A replayed optimizer on another device draws another candidate pool. Every replay row records whether it reproduced the stored query; tables are computed over all replays and again over the reproduced ones, and no statement about a stored query cites a non-reproduced replay (Task 9).

---

## 0. What planning established (2026-12-22; read-only, nothing submitted)

Verified by reading code, data or cluster state:

| item | finding |
|---|---|
| Accounts and partitions | `sbatch --test-only`, user `tranq8`: `aalto_users` is accepted on `batch-csl,batch-skl,batch-milan` (also the automatic choice when no partition is named), on `gpu-h200-141g-short,gpu-h200-141g-m`, `gpu-v100-*`, `gpu-debug` and `gpu-a100-80g,gpu-h100-80g` (the last with a start estimate in 2028, so unusable in practice). `ellis_users` on `gpu-h200-141g-ellis` and account `cs` are rejected ("Invalid account or account/partition combination specified"). Estimated starts that morning: CPU and H200 about 5 to 6 h. Fair-share of `tranq8` under `aalto_users`: 0.030. Queue empty. |
| Checkouts on Triton | `$WRKDIR/saasbo` on `feat/botorch-saasbo` at c43299c85, clean; `$WRKDIR/saasbo-bencher` on `feat/bencher-tasks` at e2f5f98fe; remote is `https://github.com/quantr03/saasbo.git`. `/scratch` quota 117 of 214 GB, 567k of 1,048k files. |
| Synthetic runs | `$WRKDIR/saasbo/runs`: 8 families × 7 methods × 10 seeds = 560 directories, 3.1 GB. `iterations.csv`: 180 rows (t = 20..199) with `r_hat_max`, `n_eff_min`, `divergences`, `num_steps_mean`, the per-group columns `r_hat_max_native`, `n_eff_min_native`, `*_ell`, `*_global`, `acq_value`, `fit_wall_s`, `acq_wall_s`, `y_mean`, `y_std`, `x_0..x_99`. `checkpoint.npz`: `X` (200, 100), `y`, `f`, `t_done`, `statuses`, `config_hash`. `coords.csv`: `t, i, native_median, p_active, sobol_hat`. `manifest.json`: `objective.S`, `f_star`, `gamma`, the acquisition constants, `env.jax_device`. |
| Sample schema, all methods | AA and PA: `mean`, `noise`, `kernel_tausq` (16,), `_a_sq`, `a_sq`, `kernel_ell` (16, 100). AL and PL: `outputscale`, `mean`, `noise`, `kernel_tausq` (16,), `_kernel_inv_length_sq`, `kernel_inv_length_sq`, `lengthscale` (16, 100). `dsp_map`: one draw, `outputscale`, `mean`, `noise`, `kernel_inv_length_sq`, `lengthscale` (1, 100). `oracle_S`: the same with (1, |S|). All files also hold `status`, `nuts_attempts`, `schema_version` (non-float). `sobol`: no samples, no `coords.csv`. |
| Bencher runs | `$WRKDIR/saasbo-bencher/runs_bencher/{rover,mopta08,lasso-dna}/<6 methods>/seed00..04`, 661 MB, the same four files and `samples/`; D = 60, 124, 180; `objective.S = []`, `f_star = NaN`; no `oracle_S`. |
| The lead reproduces | The first BO row of `aligned3/additive-amplitude/seed00` on Triton (t = 20) has most of its 100 coordinates at exactly 0.0 or 1.0. |
| Sampler state | Over all fits: excluded AA 1.00, PA 1.00, AL 0.60, PL 0.51; mean `num_steps_mean` 63.0, 63.0, 62.7, 62.7 (63 is the cap at depth 6). Results 5.7 (`tab:exp-diagnostics`, `fig:exp-diagnostics`) already reports failure rates, median largest R-hat, median smallest ESS and the share of fits with `num_steps_mean >= 62`. |
| Measured cost per iteration | Mean seconds (fit, acquisition), GPU runs: AA 46, 312; AL 45, 221; PA 49, 281; PL 40, 9. CPU runs: `dsp_map` 10, 10; `oracle_S` 1, 3. Per run: AA 17.9, PA 16.5, AL 13.3, PL 2.5 GPU-h. Bencher AA acquisition: 217 s (D = 60), 594 s (124), 897 s (180). Devices recorded in the cell manifests: H200 692, H100 222, A100 167 sessions. |
| `experiments/replay.py` | It refits NUTS on a stored run's data (the R2-D2 gate); it does not run the acquisition optimizer. Reusable: `load_source` and `dataset_at` (they refuse a run whose checkpoint, hash or standardization does not reproduce) and `Source`. `_cell()` rejects `dsp_map` and `oracle_S`, so Tier B calls `load_source`/`dataset_at` directly. |
| Rebuilding a model | `FittedGP.from_draws(cell, X, z, samples, active=...)` (`sagp/gp.py:802`) builds the batched model for a cell or for a MAP reference; `references.fit_map` itself returns its model through it, so a rebuilt model is the loop's model. The npz's non-float keys must be dropped first. |
| The optimizer | `sagp/bo.py:propose_ei`: `LogExpectedImprovement`, `optimize_acqf(q=1, num_restarts=5, raw_samples=512, options={batch_limit: 1, maxiter: 200, sample_around_best: True, sample_around_best_sigma: 1e-3, seed: rngs.sobol_seed})` inside `fork_rng` with `torch.manual_seed(rngs.torch_seed)`. BoTorch 0.18.1 (`optim/initializers.py`): pool = 512 Sobol points drawn on the CPU, then 512 points around the best 5 % by posterior mean, half from `sample_truncated_normal_perturbations`, half from `sample_perturbed_subset_dims` (probability 20/D per coordinate), both at sigma 1e-3 (`subset_sigma` is accepted and unused) and both drawn on the model's device, then shuffled; five starts by `initialize_q_batch`. `optimize_acqf` accepts `return_best_only=False`, `ic_generator`, and `options["callback"]`, which `gen_candidates_scipy` hands to scipy. |
| Ground truth | `synthobj.families.make_family(name, seed, D=100).labels` gives `S`, `s`, `ell`, `g`, `pairs` and `x_star` (D,), with 0.5 on coordinates without a main effect. The October narrative rebuilt the 80 objectives on Triton this way and matched every manifest's `f_star` to 9e-6. |
| OTSD | UAI 2025, Algorithm 1: insertion heuristic in observation order on a closed tour, `OTSD += min_i [D(tau_i, k) + D(k, tau_{i+1}) - D(tau_i, tau_{i+1})]`. Eq. (2): normalized by `Psi(d, t) = 2 sqrt(5d) (3t/2)^(1 - 1/d)`, stated for d >= 3. |
| Papenmeier Appendix D | Figures 20 and 21 plot the share of all dimensions at 0 or 1, unsplit, against the iteration, on Mopta08 and Lasso-DNA. The split of Figure 19: from the best 10 % of points of a DSP run, a dimension is "secondary" if more than half of them put it on the border, "dominant" otherwise, kept if dominant in 8 of 15 repetitions. |
| How outputs came back | The September and October snapshots were committed from the laptop under Quan's GitHub identity. The October narrative was computed in `$WRKDIR/sagp_analysis/narrative/...`, then committed on a Triton login node in the shared checkout (c43299c85, committer `tranq8@login5`) and pulled: 7,048 files including a virtualenv, landing one directory too deep (`narrative/2026-09-12-1849/2026-10-05-1053/`). Figures reached the thesis by copying PNGs into `Quan_s_Thesis_Draft/resources/results/`. |
| Already analysed | The R2-D2 comparison: `sagp_analysis/r2d2/2026-10-02-1420`, `docs/thesis/tables/study_twins.tex`, Results 5.6. Final regret per family and the oracle comparison: Results 5.2. The incumbent's boundary share on S: `narrative/2026-10-05-1053/tables/incumbent_boundary_summary.csv`. |

Inferred, to be measured by a smoke step: the CPU time of one acquisition replay on a Triton node (laptop pilot: 394 s at n = 100 and 685 s at n = 200 for AA; GPU in-loop mean 312 s); whether a CUDA replay regenerates the run's own candidate pool; every Tier C wall time; that a new branch can be pushed from Triton (the December commit was).

**Divergence from the Design brief, for the record.** The brief's §2 fixes the acquisition optimizer as "5000 Sobol candidates plus the incumbent, top-5 L-BFGS-B" on EI. The code and the thesis Methods use Papenmeier's protocol on LogEI since the migration of 2026-09-09. Tier B measures the code's optimizer. No change is asked for; the brief is the side that was superseded.

---

## 1. Decisions

**D1. Which claim each analysis tests.** The claims of Section 4.9, named for the verdict table:

| claim (4.9) | text | analysis | paper figure mirrored |
|---|---|---|---|
| SC | the sparsity prior reduces the dependence on d to a dependence on the number of active coordinates (assumed, not shown) | A6: regret against \|S\|, gap to `oracle_S`, information gain against its ceiling | none direct; the information-gain argument of Hvarfner et al. as used in 2.3 |
| HP-K | the kernel matrix stays far from diagonal in any dimension (Eq. `methods-typical-cov`) | C1; A6 information-gain ratio at D = 100 | Fig. 1, Fig. 13 |
| HP-S | the sampler's counterpart, a chain that does not mix, remains possible | A3 | none (Fig. 2 has no counterpart: nothing is optimized) |
| AQ-flat | the acquisition gradient along x_j is proportional to a_j²; an inactive coordinate is inherited from the starting point (Eq. `methods-acq-grad`) | B; A1 inheritance readout | Fig. 3, Fig. 4 left, Fig. 12 |
| AQ-act | the surface is less flat in the active coordinates than under a distance-based kernel | B, additive against product cells | Fig. 3, Fig. 4 right |
| UD-ell | the lengthscale of an inactive coordinate is determined by its prior alone | A4; C2 | Fig. 6, Fig. 7, Fig. 9 |
| UD-prior | the hyperprior is a modelling assumption | A5 (pointer) | none |
| UD-samp | undetermined directions are demanding for the sampler | A3, per parameter group | none |
| BD-act | a boundary preference in the active coordinates, present already in the prior | A1 on active coordinates whose optimum is interior | Fig. 20, Fig. 21 |
| BD-inact | the inactive coordinates are not moved | A1; B | Fig. 20, Fig. 21 |
| BD-faces | boundary uncertainty is resolved on the 2s faces, not the 2^s vertices | A1 face-coverage readout | none |
| (2.3) | exploration: local search with RAASP, random search without | A2 | Fig. 5, Fig. 10 |

Each verdict is one of `supported`, `contradicted`, `not determined`, with the number it rests on. `report.py` writes the table whatever the outcome. By Quan's decision of 2026-12-22 the whole of Section 4.9, derivations and expectations, moves into the new Results subsection, where each expectation stands immediately before its test (§5, Q1).

**D2. The active/inactive split, per setting.** One function, `coordinate_groups`, returns boolean masks; every analysis takes its groups from it.

| setting | groups |
|---|---|
| synthetic, every method including `dsp_map`, `oracle_S`, `sobol` | `active` = the objective's `S` (a property of the objective, so `dsp_map` needs no notion of its own), `inactive` = the rest; `active` divides into `active_opt_bound` and `active_opt_interior` by whether `x_star[j]` is within 1e-9 of 0 or 1. This is the control for where the optimum sits: a boundary preference is read only on `active_opt_interior`, and on `active_opt_bound` the share at the *correct* end is reported beside the share at either end. |
| interaction families | as above, plus `active_paired` (4 of the 5 coordinates) and `active_unpaired`; `x_star` of a paired coordinate is its block maximizer. |
| per-model view, any setting | `model_active` at t = `coords.csv`'s `p_active >= 0.5`, `model_inactive` the rest. For `dsp_map` this is its ARD lengthscales under the same rule the cells use. Not available for `sobol`. Because these groups are thresholds of the cell's own draws, the contraction of the local scales (`_a_sq`, `_kernel_inv_length_sq`) on them measures the selection and not the data: the driver computes contraction on model groups for `kernel_ell` only (ledger ruling R19, from the Task 5 review). |
| Bencher | no true S. Primary: unsplit, as Figures 20 and 21. Second: `dominant` / `secondary` by Papenmeier's own rule applied to our `dsp_map` runs (best 10 % of the 200 points per run; dominant if dominant in at least 3 of 5 seeds); one split per task, the same for every cell. Third: `model_active` / `model_inactive` per cell. `oracle_S`-type quantities and `x_star` controls do not exist there. |

**D3. Pooling and precision of draw-based readouts.** A fit keeps 16 draws, and in AA and PA the smallest effective sample size is about 6 of 256, so a fit carries a handful of independent draws per scalar. Therefore: (a) nothing is reported per coordinate and per fit beyond the median that `coords.csv` already holds; (b) distributional readouts pool coordinates within a group and the five fits t-2..t+2 around each grid point `T_GRID = (20, 30, 40, 60, 80, 100, 125, 150, 175, 199)` (separate chains on nearly the same data): at least 90 × 16 × 5 = 7,200 values for inactive coordinates and 3 × 16 × 5 = 240 for the active ones of Aligned-3; (c) each run yields one number per grid point, and the reported value is the median over the 10 seeds with a bootstrap interval over seeds. With 10 seeds the interval of a median is wide and an exact two-sided sign test cannot go below 2/1024; the text says so. `share_fits_ok` is reported beside every number, and AL and PL are also shown restricted to fits that passed.

**D4. What a replay is and what is claimed from it.** At (run, t) the replay holds the run's exact data (`dataset_at`), its exact 16 draws, and its seeds `iteration_rngs(seed, t)`. Three kinds of statement follow, in decreasing strength:

1. *Deterministic given the draws:* the LogEI value and gradient at any point, in particular at the stored query `X[t]` and at the stored incumbents. This is the direct test of Eq. `methods-acq-grad` and needs no random number. The logged `acq_value` of row t is recomputed at `X[t]` as the cross-check that the rebuilt model is the run's.
2. *One draw of the optimizer's randomness:* the candidate pool, the five starts, their end points, the L-BFGS-B iteration counts. On a CPU the Sobol half of the pool is the run's own (it is drawn on the CPU from `sobol_seed`), while the 512 points around the best are drawn on the model's device, so a CPU replay draws them afresh from the same law. Statements are distributional over (run, t): displacement per coordinate group, the share of winners from each pool part, iteration counts.
3. *About the stored query itself:* only where `reproduced` is true (the replayed winner equals `X[t]` to 1e-6 in every coordinate), plus what needs no replay at all: the inheritance readout of A1 and the sign of the gradient at `X[t]` on coordinates at a bound.

Not claimed: that a stored query came from a given pool part when the replay did not reproduce it; anything about the Bencher runs (Tier B covers the synthetic runs only: one replay there costs 10 to 15 minutes).

**D5. Layout.**

```
sagp_analysis/mechanism/            code beside the existing analysis code; outputs dated
  README.md
  common.py        inventory, loaders, groups, seed bootstrap, the out-inside-runs guard
  boundary.py      A1
  otsd.py          A2
  sampler.py       A3, A5 pointer
  complexity.py    A6 a, b
  hyper.py         A4
  prior_draws.py   A4: prior draws of every site of the four cells        (needs sagp)
  infogain.py      A6 c                                                    (needs sagp)
  kernel_dim.py    C1                                                      (needs sagp)
  ell_profile.py   C2 b                                                    (needs sagp)
  sobol_fits.py    C2 a: CLI around experiments.identify.identify          (needs sagp)
  acq_tables.py    B: tables from the replay records
  tier_a.py        the Tier A driver: tables | infogain | merge              (needs sagp)
  figures.py       every figure, from tables/ only                         (analysis venv)
  report.py        REPORT.md, verdicts.csv, summary.json
  fixture.py       a 2-family, 3-method, 2-seed runs tree with known answers
  test_*.py        one file per module
  run_tierA.sbatch  run_infogain.sbatch  run_kernel_dim.sbatch  run_profile.sbatch  run_figures.sbatch
  out/<STAMP>/{parts,tables,figures,logs}/, REPORT.md, verdicts.csv, summary.json
experiments/acq_replay.py           B: beside replay.py
tests/test_acq_replay.py
slurm/mech_acq_replay.sbatch  slurm/mech_sobol_fits.sbatch
runs_mech/{acq_replay,sobol_fits}/  raw records on Triton, git-ignored, never copied
```

Table code uses numpy and `csv` and returns `list[dict]`, so `MECH` runs under the one conda environment on the laptop and on a login node. `sagp_analysis/` is not a package: scripts insert the repository root into `sys.path`, as `compute_labels.py` does. Tests of the analysis live beside it (as `sagp_analysis/r2d2/latest/test_analyze.py` does); only `tests/test_acq_replay.py` joins `tests/`, which moves the thesis macro `\SOnumTestCount` (Task 9 regenerates `docs/thesis/tables/numbers.tex` alone). `slurm/work/` is not used: a thesis table globs it.

**D6. Code to Triton, results back.** Laptop: `git worktree add --no-checkout ../saasbo-mechanism -b feat/mechanism-analyses c43299c85`, sparse checkout without `runs*/` and without the snapshot virtualenvs (the Bencher worktree's recipe; the tracked tree is 3.5 GB), push. Triton: `git -C $WRKDIR/saasbo fetch origin`, then `git -C $WRKDIR/saasbo worktree add --no-checkout $WRKDIR/saasbo-mechanism feat/mechanism-analyses` and the same sparse set. Back (Quan's decision, Q3): rsync, then a commit on the laptop. From the laptop, `rsync -a --exclude parts --exclude logs triton.aalto.fi:/scratch/work/tranq8/saasbo-mechanism/sagp_analysis/mechanism/out/<STAMP>/ ../saasbo-mechanism/sagp_analysis/mechanism/out/<STAMP>/` brings `tables/`, `figures/`, `REPORT.md`, `verdicts.csv` and `summary.json` (expected under 30 MB); they are committed by path in `../saasbo-mechanism` under Quan's identity, as the September and October snapshots were. Nothing is committed on Triton, whose worktree only ever pulls. Figures are copied to `Quan_s_Thesis_Draft/resources/results/mechanism/`.

**D7. Jobs.** All `--account=aalto_users`. `SMOKE=1` with `--array=0` restricts any job to `aligned3`, `additive/amplitude`, seed 0 (plus that seed's `sobol` and `dsp_map` runs where a readout is defined relative to them) and writes to `out/smoke-<STAMP>/`.

| job | script | partition | array | per task | time | writes |
|---|---|---|---|---|---|---|
| A tables | `run_tierA.sbatch` | CPU | 0-10: eight families, then `rover`, `mopta08`, `lasso-dna` | 2 CPU, 8 G | 00:45 | `out/<STAMP>/parts/` |
| A information gain | `run_infogain.sbatch` | CPU | 0-7 by family | 4 CPU, 16 G | 03:00 | `parts/` |
| merge, figures, report | `run_figures.sbatch` | CPU | none; `--dependency=afterok:<A jobs>` | 2 CPU, 8 G | 00:30 | `tables/`, `figures/`, `REPORT.md` |
| B replay | `slurm/mech_acq_replay.sbatch` | CPU | 0-47: family = i / 6, method = i % 6 | 4 CPU, 24 G | 14:00 | `runs_mech/acq_replay/` |
| B reproduction probe | same script, `DEVICE=gpu` | GPU | 0 | 1 GPU, 1 CPU, 32 G | 01:00 | `runs_mech/acq_replay_gpu/` |
| C1 kernel and dimension | `run_kernel_dim.sbatch` | CPU | 0-3 by cell | 4 CPU, 24 G | 03:00 | `parts/` |
| C2a Sobol-design fits | `slurm/mech_sobol_fits.sbatch` | GPU | 0-7: family = i / 4, cell = i % 4 | 1 GPU, 1 CPU, 32 G | 04:00 | `runs_mech/sobol_fits/` |
| C2b profiles | `run_profile.sbatch` | CPU | none | 4 CPU, 16 G | 01:00 | `parts/` |

GPU or CPU: Tier A is CPU only. Tier B is fine on CPU (statements 1 and 2 of D4 do not depend on the device); a one-task GPU probe measures the reproduction rate. Tier C1 and C2b are CPU. C2a runs NUTS and wants a GPU: about 1 minute per fit there against up to 2.8 h for AA at n = 200 on a CPU.

---

## 2. Tasks, in execution order

### Task 0: Brief, plan, ledger, worktrees

**Files:** Create `docs/superpowers/specs/2026-12-22-mechanism-analyses-brief.md` (Quan's request, verbatim), `docs/superpowers/plans/2026-12-22-mechanism-analyses.md` (this file), `.superpowers/sdd/2026-12-22-mechanism-analyses/progress.md`.

- [ ] Run `ListAgents`; record live peers. In the main checkout run `git branch --show-current` and `git status --porcelain | wc -l`; change nothing there.
- [ ] Create the laptop worktree per D6; verify `git -C ../saasbo-mechanism branch --show-current` prints `feat/mechanism-analyses` and `ls ../saasbo-mechanism/runs` fails.
- [ ] Write the three files in the worktree (the ledger in the main checkout by absolute path); commit the brief and the plan by path.
- [ ] Baseline: `PART_A`, `PART_B`, `BIT` in the worktree; record the counts in the ledger.
- [ ] Record Quan's decisions of §5 in the ledger as rulings R0-R9.

### Task 1: `common.py` and the fixture

**Files:** Create `sagp_analysis/mechanism/common.py`, `fixture.py`, `test_common.py`, `README.md`.

**Interfaces (produces):**

```python
FAMILIES: tuple[str, ...]            # the eight, in the narrative's order
BENCH_TASKS = ("rover", "mopta08", "lasso-dna")
CELL_DIRS = ("additive-amplitude", "additive-lengthscale", "product-amplitude", "product-lengthscale")
REFERENCE_DIRS = ("dsp_map", "oracle_S", "sobol")
SHORT = {"additive-amplitude": "AA", "additive-lengthscale": "AL", "product-amplitude": "PA", "product-lengthscale": "PL"}
T_BINS = ((20, 39), (40, 99), (100, 199))
T_GRID = (20, 30, 40, 60, 80, 100, 125, 150, 175, 199)

@dataclass(frozen=True)
class Run:
    dir: Path; family: str; method: str; seed: int; D: int; n_init: int
    S: tuple[int, ...]; f_star: float; gamma: float; device: str
    X: np.ndarray; y: np.ndarray; f: np.ndarray        # (T, D), (T,), (T,) from checkpoint.npz
    rows: list[dict[str, str]]                         # iterations.csv without the x_* columns

def guard_out(out: Path, *runs: Path) -> None                     # ValueError if out is, or lies in, a runs root
def load_run(run_dir: Path) -> Run                                 # ValueError unless t_done == T - 1, 180 rows,
                                                                   # row t's x_* == X[t] exactly, regret == f_star - max f[:t+1] (synthetic)
def iter_runs(root: Path, families, methods, seeds) -> Iterator[Run]
def inventory(root: Path, families, methods, seeds) -> list[dict]  # expected, found, complete, n_samples, n_coords_rows
def load_draws(run: Run, t: int) -> dict[str, np.ndarray] | None   # float arrays only; None if the file is absent
def native_site(draws: dict[str, np.ndarray]) -> str               # "a_sq" or "kernel_inv_length_sq"
def x_star_for(run: Run, repo: Path) -> np.ndarray                 # make_family(...).labels.x_star; ValueError if |f_star - manifest| > 1e-4
def coordinate_groups(run: Run, x_star: np.ndarray | None) -> dict[str, np.ndarray]   # D2; ValueError for "active" when S is empty
def model_active(run: Run, t: int) -> np.ndarray | None            # coords.csv p_active >= 0.5; None for sobol
def dominant_mask(dsp_runs: list[Run], top_frac: float = 0.10, min_seeds: int = 3) -> np.ndarray
def seed_interval(by_seed: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]   # median, 2.5 %, 97.5 %
def write_csv(path: Path, rows: list[dict]) -> None
```

`fixture.build(root)` writes a runs tree in the stored format (D = 6, T = 8, n_init = 3, S = (1, 4), two families, methods `additive-amplitude`, `dsp_map`, `sobol`, two seeds) whose `X` is fixed by hand: its docstring lists the matrix, so every later test states its expected number from it.

- [ ] Write the failing tests: `test_guard_out_refuses_inside_runs`; `test_load_run_refuses_row_mismatch` (one `x_3` edited in the CSV); `test_load_draws_drops_non_float_and_returns_none_when_absent`; `test_groups_split_by_x_star` (S = (1, 4), `x_star[1] = 1.0`, `x_star[4] = 0.37` gives `active_opt_bound = {1}`, `active_opt_interior = {4}`); `test_groups_refuse_true_split_without_S`; `test_dominant_mask_rule` (a coordinate on the border in 2 of the 3 best points of 3 of 5 seeds is secondary); `test_seed_interval_of_constant_is_degenerate`; `test_inventory_counts_missing`.
- [ ] Run `MECH`: all fail. Implement. Run `MECH`: all pass.
- [ ] Commit.

### Task 2: `boundary.py` (A1: boundary share, inheritance, faces)

Tests claims BD-act, BD-inact, BD-faces and the no-replay half of AQ-flat; mirrors Figures 20 and 21.

**Interfaces:**

```python
BANDS = (0.0, 0.005, 0.05)          # exact; five RAASP sigmas; the band of the thesis's Eq. boundary-volume
def at_bound(X: np.ndarray, band: float) -> np.ndarray                      # bool: x <= band or x >= 1 - band
def boundary_rows(run, groups) -> list[dict]      # per (t >= n_init, group, band): share, n_coords; for groups with x_star: share_correct_end
def inheritance_rows(run, groups) -> list[dict]   # per (t >= n_init, group): parent, share_equal, share_near, share_new_bound, share_other
def face_rows(run, groups) -> list[dict]          # per t: faces_visited (of 2|S|), vertices_visited, queries_at_a_vertex
def summarize(rows, by=("family", "method", "group", "band", "t_bin")) -> list[dict]   # per-run mean, then median and interval over seeds
```

Inheritance: the parent of query t is the earlier point (initial design included) with the most coordinates exactly equal to the query's; ties go to the later point. Per group, a coordinate is `equal` (same float as the parent's), `near` (differs by at most 5e-3), `new_bound` (at 0 or 1 where the parent is not at that end), or `other`. Section 4.9's sentence predicts `equal` or `near` for inactive coordinates when the start was a perturbed incumbent, and `other` when it was a Sobol point; `new_bound` is what it does not predict.

- [ ] Write the failing tests on the fixture: `test_boundary_share_exact` (the fixture's inactive share at band 0 over its five BO rows is 13/20, stated in the fixture docstring); `test_band_is_monotone`; `test_share_correct_end`; `test_inheritance_counts` (a query copying its parent in 4 of 6 coordinates and moving one to 1.0 gives `share_equal = 4/6`, `share_new_bound = 1/6`); `test_faces` (queries at (0, 0) and (1, 0) on a 2-coordinate S: 3 of 4 faces, 2 vertices); `test_sobol_run_has_zero_exact_share`.
- [ ] Run, fail, implement, pass, commit.

**Job cross-checks (Task 7):** (i) for `aligned10`, the mean over runs of the incumbent's share of S at a bound equals `incumbent_boundary_summary.csv` (AA 0.50, AL 0.51) to two decimals; (ii) every `sobol` run has exact-bound share 0; (iii) the lead: inactive exact share for AA, AL, PA, PL, `dsp_map` on Aligned-3 and Decoupled is printed beside the laptop numbers (0.75-0.78, 0.96, 0.82-0.85, 0.78-0.96, 0.25-0.30); a disagreement is a finding to report, not an error.

### Task 3: `otsd.py` (A2: exploration)

Mirrors Figures 5 and 10.

**Interfaces:**

```python
def otsd_path(X: np.ndarray) -> np.ndarray          # (T,): Algorithm 1's running value; element k is the tour over the first k + 1 points
def psi(d: int, t: np.ndarray) -> np.ndarray        # 2 * sqrt(5 d) * (1.5 t) ** (1 - 1 / d); ValueError for d < 3
def nn_step(X: np.ndarray) -> np.ndarray            # (T,): distance to the nearest earlier point / sqrt(d); NaN at 0
def otsd_rows(run, groups) -> list[dict]            # per t and space in {full, active, inactive, dominant, secondary, model_active, model_inactive}:
                                                    # otsd, otsd_norm (NaN when the space has d < 3), nn_step
def summarize(rows, sobol_rows) -> list[dict]       # adds ratio_to_sobol = otsd / otsd of the same (family, seed)'s sobol run at the same t
```

The tour covers all observations in order, the 20 initial points included, as in the paper. A projected space is the column subset; a model-based space uses the mask at the final iteration so that the space does not change along the tour. The paired ratio to the `sobol` run is the primary readout (the initial design is shared per seed, so the ratio is 1 through t = 19); `otsd_norm` is reported for comparison with the paper's scale.

- [ ] Write the failing tests:

```python
def test_otsd_collinear():      # 0, 1, 0.5 on one axis of R^3: closing the 2-tour costs 2, the midpoint inserts for free
    X = np.array([[0, 0, 0], [1, 0, 0], [0.5, 0, 0]], float)
    assert np.allclose(otsd_path(X), [0.0, 2.0, 2.0])
def test_otsd_square():         # corners in order: 0, 2, 2 + sqrt 2, 4
    X = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    assert np.allclose(otsd_path(X), [0.0, 2.0, 2.0 + 2 ** 0.5, 4.0])
def test_psi_value():           assert np.isclose(psi(3, np.array([2.0]))[0], 2 * 15 ** 0.5 * 3 ** (2 / 3))
def test_psi_refuses_d_below_3(): ...
def test_duplicate_point_adds_nothing(): ...
def test_projection_is_column_subset(): ...     # otsd_rows' "active" equals otsd_path(X[:, S])
def test_uniform_points_stay_below_bound():     # 200 uniform points, d = 100, seed 0: otsd / psi < 1 at every t >= 2
```

- [ ] Run, fail, implement, pass, commit.

**Job cross-checks:** `otsd` in the full space at t = 19 is identical across the seven methods of a (family, seed); `otsd_norm` of every `sobol` run is below 1 at t = 199.

### Task 4: `sampler.py`, `complexity.py` (A3, A5, A6 a and b)

**Interfaces:**

```python
def sampler_rows(run) -> list[dict]     # per t: status, r_hat_max, n_eff_min, divergences, num_steps_mean, the six per-group columns,
                                        # at_cap = num_steps_mean >= 62 (the convention of Results 5.7),
                                        # sat_lo = clip(m - 62, 0, 1), sat_hi = clip((m - 1) / 62, 0, 1)
def sampler_summary(rows) -> list[dict] # per (family, method, 20-iteration bin): medians, share excluded, share at_cap, and which group
                                        # (native, ell, global) holds the largest R-hat
def regret_rows(run) -> list[dict]      # per t in T_GRID: z = log10 regret
def size_contrast(rows) -> list[dict]   # per method and t: median z on aligned3 and aligned10, their difference, Mann-Whitney p (unpaired:
                                        # the 20 objectives are different functions), and per family the paired gap to oracle_S with a sign test
def r2d2_pointer(repo: Path) -> dict    # the files and table labels of the existing analysis; asserts they exist; computes nothing
```

Tree depth: only the mean number of leapfrog steps per fit, m, is stored. A transition is saturated when it completes the full depth-6 tree, 63 steps. NumPyro's `num_steps` also counts the leaves of a last subtree that was abandoned on a U-turn, so an unsaturated transition can take any number of steps from 1 to 62, not only 1, 3, 7, 15, 31 (the task review ran NumPyro 0.21.0 at depth 6 and saw 15, 31, 47 and 63). With p the share of saturated transitions, 63p + (1 - p) <= m <= 63p + 62(1 - p), so p lies in `[m - 62, (m - 1) / 62]` and equals 1 when the mean is 63. The exact share is not recoverable from the stored runs. (Amended 2026-12-22, ledger ruling R18: the first version of this plan assumed complete trees and gave the lower bound (m - 31) / 32, which is not a bound.)

- [ ] Write the failing tests: `test_saturation_bounds` (m = 63 gives (1, 1); m = 31 gives (0, 30/62); m = 47 gives (0, 46/62); m = 62.7 gives (0.7, 61.7/62)); `test_group_with_largest_rhat`; `test_size_contrast_on_fixture` (hand-set regrets: difference of medians 0.5); `test_r2d2_pointer_lists_existing_files`.
- [ ] Run, fail, implement, pass, commit.

**Job cross-check:** the all-fits summary reproduces `tab:exp-diagnostics` (`docs/thesis/tables/study_diagnostics_cost.tex`): AA 100 %, 1.51, 5.9, 99.7 %; PL 51.2 %, 1.10, 23.9, 94.9 %; and the medians of final z reproduce `study_final_regret.tex` for Aligned-3 and Aligned-10.

### Task 5: `hyper.py`, `prior_draws.py` (A4)

Tests UD-ell; mirrors Figures 6 and 9, and Figure 19 on the Bencher runs (Q4: `trajectory_rows` runs on the three tasks with the `dominant`/`secondary` and `model_active`/`model_inactive` groups; `contraction_rows` too, since it needs no ground truth).

**Interfaces:**

```python
PRIOR_LOG_SD = {"kernel_ell": 1.5, "_a_sq": math.pi / 2, "_kernel_inv_length_sq": math.pi / 2}   # natural log; LogNormal(0, 1.5), half-Cauchy(1)
def trajectory_rows(run, groups) -> list[dict]
    # per (t, group, site): median and quartiles of log10 site over coordinates x draws; for scalars (kernel_tausq, noise, outputscale) per t
def contraction_rows(run, groups, prior: dict[str, np.ndarray]) -> list[dict]
    # per (t in T_GRID, group, site in PRIOR_LOG_SD): pooled per D3; var_ratio = var(log draws) / var(log prior draws),
    # contraction = 1 - var_ratio, ks = two-sample KS distance to the prior draws, shift = difference of medians of the log,
    # within_sd = median over coordinates of the sd of the log over one fit's 16 draws, n_values, share_fits_ok
# prior_draws.py
def prior_draws(cell_key, D: int, n: int, seed: int) -> dict[str, np.ndarray]   # every site of the cell's PyroModel with the likelihood removed
```

Sites: amplitude cells `a_sq`, `_a_sq`, `kernel_ell`, `kernel_tausq`, `noise`; lengthscale cells `kernel_inv_length_sq`, `_kernel_inv_length_sq`, `lengthscale`, `kernel_tausq`, `outputscale`, `noise`; `dsp_map` and `oracle_S` trajectories only. The claim is read on `kernel_ell` of the inactive group in AA and PA: "determined by its prior alone" predicts contraction near 0 and a small KS distance, against a clearly positive contraction on the active group. The local scales `_a_sq` and `_kernel_inv_length_sq` have the same half-Cauchy(1) prior in all four cells, which gives one readout that is comparable across the columns of the design. `within_sd` separates a chain that explores the prior from one that is stuck at a prior-like value per coordinate; both give a pooled distribution that looks like the prior.

- [ ] Write the failing tests: `test_contraction_zero_on_prior_draws` (20,000 draws from LogNormal(0, 1.5): |contraction| < 0.05, ks < 0.02); `test_contraction_one_on_constant`; `test_pooling_window_truncates_at_ends`; `test_prior_draws_match_declared_priors` (`kernel_ell`: sd of log 1.5 ± 0.03; `_a_sq`: median 1.0 ± 0.05; for AA at D = 100 the number of coordinates with `a_sq > ACTIVE_EPS` has median 37 ± 2, the calibration target recorded in the R2-D2 plan §0); `test_trajectory_groups_on_fixture`.
- [ ] Run, fail, implement, pass, commit.

**Job cross-check:** for three (run, t) per family, the median over the 16 draws of the native site equals `coords.csv`'s `native_median` to 1e-9 relative, for every coordinate.

### Task 6: `infogain.py` (A6 c)

Tests SC and HP-K at D = 100.

**Interfaces:**

```python
def info_gain(K: np.ndarray, noise: float) -> tuple[float, float]
    # (0.5 * logdet(I + K / noise), 0.5 * sum(log1p(diag(K) / noise))); the second is Hadamard's bound, which for a constant
    # diagonal sigma_f^2 is the thesis's n/2 * log(1 + sigma_f^2 / sigma_n^2)
def kernel_matrix(method: str, X: np.ndarray, draws: dict, s: int, active: np.ndarray | None) -> np.ndarray   # sagp.gp.KERNELS[key][0]
def infogain_rows(run, ts=T_GRID) -> list[dict]   # per (t, draw): n, ig, ceiling, ratio, offdiag_sd_over_mean_diag, noise
```

`noise` is the draw's value floored at BoTorch's `MIN_INFERRED_NOISE_LEVEL` (1e-4), the value prediction uses. A ratio of 1 means the n observations are mutually uninformative (the collapsed, diagonal kernel matrix); the claim HP-K predicts a ratio well below 1 for the additive cells. `offdiag_sd_over_mean_diag` is compared with Eq. `methods-typical-cov`'s `s^(-1/2) * sqrt(0.60)` for s equal amplitudes at lengthscale 0.5.

- [ ] Write the failing tests: `test_ig_diagonal_kernel_reaches_ceiling` (K = 2 I, noise 0.5, n = 5: both equal 2.5 log 5); `test_ig_rank_one` (K = 2 · 11ᵀ, n = 5, noise 0.5: ig = 0.5 log 21); `test_ratio_at_most_one_on_random_psd`; `test_kernel_matrix_matches_model` (for each of the four cells with hand-made draws at n = 6, D = 5: `k(x, x) - k K^-1 k` from `kernel_matrix` equals the latent variance of `FittedGP.from_draws(...).posterior(x, observation_noise=False)` to 1e-8); `test_typical_covariance_ratio` (AA, 5 equal amplitudes, lengthscale 0.5, 2,000 uniform points: off-diagonal sd over mean diagonal within 0.01 of `sqrt(0.60 / 5)` = 0.346, the number stated in Section 4.9).
- [ ] Run, fail, implement, pass, commit.

### Task 7: Figures, report, the Tier A jobs

**Files:** Create `figures.py`, `report.py`, `run_tierA.sbatch`, `run_infogain.sbatch`, `run_figures.sbatch`, `test_report.py`; `out/.gitignore`.

`run_tierA.sbatch` runs `boundary`, `otsd`, `sampler`, `complexity`, `hyper` (after one `prior_draws` call per cell) for its family or Bencher task under the conda environment and writes `parts/<analysis>__<family>.csv`. The Python entry point is `sagp_analysis/mechanism/tier_a.py` with subcommands `tables`, `infogain` and `merge` (ledger ruling R20; its requirements, the nine job cross-checks included, are written out in the workspace file `task-7-addendum.md`, and the task is executed as 7a, the driver, and 7b, report, figures and sbatch files). `run_figures.sbatch` concatenates the parts, runs `report.py` (conda environment) and `figures.py` (analysis venv). Figures follow `narrative/2026-10-05-1053/figures.py`: its `COLOR`, `SHORT`, `MARK` tables and rcParams, PNG at 200 dpi plus PDF. Figure list: `boundary_by_iteration` (rows: active-interior, active-at-bound, inactive; one panel per family; all seven methods), `boundary_bencher` (unsplit, the layout of Figures 20 and 21, plus the two splits), `inheritance`, `otsd_ratio` (full, active, inactive), `otsd_bencher`, `sampler_by_iteration` (R-hat by group, ESS, saturation bounds), `hyper_trajectories`, `contraction`, `regret_vs_size`, `infogain_ratio`.

`report.py` writes `verdicts.csv` (D1's claims; columns `claim, expectation, readout, value, interval, verdict, table, figure`) from thresholds fixed here, before any number is seen: BD-inact is `contradicted` if the median over seeds of the inactive exact-bound share of AA exceeds 0.10 on at least 6 of the 8 families, `supported` if it is below 0.02 on at least 6; UD-ell is `supported` if the inactive `kernel_ell` contraction of AA is below 0.10 with KS below 0.10 at t = 199 on at least 6 families and the active contraction exceeds it by 0.20; every other claim's rule is written in `report.py`'s module docstring in the same form before Task 8 runs, and the ledger records the commit.

- [ ] Write `test_report.py`: `test_verdict_rules_on_synthetic_tables` (hand-made tables giving each of the three verdicts for BD-inact and UD-ell); `test_every_claim_of_D1_has_a_rule`.
- [ ] Write the three sbatch files with D7's headers, `set -euo pipefail`, the thread exports, the `REPO != $WRKDIR/saasbo` assertion, `echo` of node, start time and `git -C $REPO rev-parse --short HEAD`.
- [ ] Laptop dry run of the whole chain on the fixture tree (figures skipped where matplotlib is absent).
- [ ] Run `MECH`; commit; push the branch.

### Task 8: Tier A on Triton

- [ ] Create the Triton worktree per D6. `$WRKDIR/.conda_envs/saasbo/bin/python -m pytest -q sagp_analysis/mechanism` on the login node (seconds).
- [ ] `sbatch --test-only` with each script's header; record the answers.
- [ ] **[SUBMITS TO TRITON]** Smoke: `sbatch --export=ALL,SMOKE=1,STAMP=<stamp>,REPO=$WRKDIR/saasbo-mechanism --array=0 sagp_analysis/mechanism/run_tierA.sbatch` and the same for `run_infogain.sbatch` (one family, one cell, one seed; minutes).
- [ ] Read the smoke output: the files listed in the README exist; `inventory.csv` shows the one run complete; Task 2's cross-check (ii), Task 3's two and Task 5's pass on that run, and Task 4's summary of the one run equals a hand count from its `iterations.csv`; wall time and peak memory (`sacct`) are recorded. Stop here if any check fails.
- [ ] **[SUBMITS TO TRITON]** Full: `run_tierA.sbatch` (array 0-10), `run_infogain.sbatch` (array 0-7), then `run_figures.sbatch` with `--dependency=afterok:<both>`.
- [ ] Check: `inventory.csv` reports 560 synthetic and 90 Bencher runs complete; all job cross-checks of Tasks 2-5 pass and are copied into the ledger with their numbers; `git -C $WRKDIR/saasbo status --porcelain` is empty and `find $WRKDIR/saasbo/runs $WRKDIR/saasbo-bencher/runs_bencher -newer <stamp file> | head` prints nothing.
- [ ] Bring back per D6 (rsync, commit on the laptop); copy the figures into `Quan_s_Thesis_Draft/resources/results/mechanism/`.
- [ ] **Gate GA (Quan reads):** the verdict table of Tier A, with the boundary shares beside the laptop lead. Tier B's scope is confirmed here, and the full submissions of Tasks 8, 10, 11 and 12 wait for Quan's word.

### Task 9: `experiments/acq_replay.py` (Tier B code)

Tests AQ-flat and AQ-act; mirrors Figures 3, 4, 12 and the gradient panel of Figure 13.

**Files:** Create `experiments/acq_replay.py`, `tests/test_acq_replay.py`, `sagp_analysis/mechanism/acq_tables.py`, `test_acq_tables.py`. Regenerate `docs/thesis/tables/numbers.tex` alone (`regen_tables.generate_all` into a temporary directory, copy the one file).

**Interfaces:**

```python
REPLAY_T = (20, 40, 100, 199)
def rebuild(source: Source, t: int) -> tuple[FittedGP, float]
    # dataset_at(source, t), the float sites of samples/t###.npz, FittedGP.from_draws (active = S for oracle_S); best_f = max z
def log_ei_by_draw(fitted: FittedGP, x: torch.Tensor, best_f: float) -> torch.Tensor     # (L,): log EI of each draw at x, differentiable
@contextmanager
def recording() -> Iterator[Record]
    # record-only wrappers, originals called unchanged: botorch.optim.initializers.sample_truncated_normal_perturbations,
    # .sample_perturbed_subset_dims, .initialize_q_batch (pool, values, chosen rows) and botorch.optim.optimize.gen_candidates_scipy
    # (start, end, value, and the number of scipy callbacks = L-BFGS-B iterations, per restart)
def replay_acquisition(fitted, best_f, rngs, cfg, x_stored: np.ndarray) -> dict[str, np.ndarray]
    # runs sagp.bo.propose_ei's exact call inside recording(); returns pool_X (1024, D), pool_val, pool_kind in {sobol, perturb_all, raasp},
    # start_idx (5,), start_X, end_X, end_val, nit (5,), winner, x_replay (D,), reproduced, max_abs_diff,
    # grad_start (5, D), grad_end (5, D), grad_stored (D,), grad_stored_by_draw (L, D), ei_weight (L,), val_stored
def run_acq_replay(runs, out, *, family, seed, method, ts=REPLAY_T) -> Path
    # <out>/<family>/<method-dir>/seed##/t###.npz and acq_replay.csv (one row per t, written last; a complete row is skipped on resume)
```

`acq_replay.csv` columns: `t, n, method, family, seed, device, source_device, reproduced, max_abs_diff, val_stored, logged_acq_value, winner_kind, nit_0..nit_4, wall_s`. `acq_tables.py` aggregates per (family, method, t, group): mean per-coordinate displacement `|end - start|`, the share of coordinates moved by more than 1e-6, the share moved onto a bound, the share of starts and of winners by pool kind, the distribution of `nit`, the median of `|grad|` per coordinate at starts and at the stored query, the Spearman correlation across coordinates between `|grad_stored_j|` and the median over draws of the native relevance, the share of an inactive coordinate's gradient that comes from its largest single draw (`ei_weight * grad_stored_by_draw`), and on coordinates of `X[t]` at a bound the share whose gradient points outward. The last three test Quan's reading of the lead: a small, consistent gradient from a few draws with non-negligible relevance, followed by L-BFGS-B running to the bound.

- [ ] Write the failing tests (hand-made draws at n = 12, D = 6, no sampler; each under 10 s):

```python
def test_replay_equals_propose_ei():          # same fitted, best_f, rngs on the CPU:
    assert np.array_equal(replay["x_replay"], propose_ei(fitted, best_f, rngs, t)[0])      # the wrappers change nothing
def test_pool_kinds_partition_the_pool():     # 512 sobol; with D >= 20: 256 perturb_all, 256 raasp; rows match the recorded sets exactly
def test_raasp_rows_copy_most_coordinates():  # a raasp row equals one of the best points in at least D - 15 coordinates at D = 40
def test_log_ei_by_draw_matches_botorch():    # logsumexp(log_ei_by_draw) - log L == LogExpectedImprovement(model, best_f)(x) to 1e-8
def test_gradient_zero_for_zero_amplitude():  # additive/amplitude with a_sq[:, 3] = 0 in every draw: grad_stored[3] == 0.0
def test_gradient_scales_with_amplitude():    # one draw; a_sq[0, 3] multiplied by 1e-3: the d k / d x_3 part of the gradient scales by 1e-3
def test_rebuild_refuses_tampered_checkpoint():   # dataset_at's refusal propagates
def test_out_inside_runs_is_refused():
def test_resume_skips_complete_rows():
```

- [ ] Run, fail, implement, pass. Run `PART_A`, `PART_B`, `BIT`, `tests/test_layering.py`. Commit.

### Task 10: Tier B on Triton

`slurm/mech_acq_replay.sbatch`: array 0-47, `FAMILIES[i / 6]`, method `METHODS[i % 6]` over the four cells, `dsp_map`, `oracle_S`; each task loops seeds 0-9 with `srun python -m experiments.acq_replay --runs "$RUNS" --out "$OUT" --family ... --seed ... --method ... --t 20,40,100,199 || status=1`, as `slurm/r2d2_replay.sbatch` does. Resubmitting resumes. The script's header is the CPU one. The probe alone runs on a GPU: it is submitted with `--partition=gpu-h200-141g-short,gpu-h200-141g-m --gpus=1 --cpus-per-task=1 --mem=32G --time=01:00:00 --export=ALL,DEVICE=gpu,...` on the command line, which overrides the header, and `DEVICE=gpu` makes the script set the GPU thread and `TORCH_DISABLE_NATIVE_JIT` exports and write to `runs_mech/acq_replay_gpu/`.

- [ ] `sbatch --test-only` for the CPU header and for the GPU probe.
- [ ] **[SUBMITS TO TRITON]** Smoke, CPU: `SMOKE=1 --array=0` (aligned3, additive/amplitude, seed 0, t = 20 and 100).
- [ ] **[SUBMITS TO TRITON]** Reproduction probe, GPU: the same two replays plus `product/lengthscale`, seeds 0 and 1, into `runs_mech/acq_replay_gpu/` (about 12 replays, under 1 GPU-hour).
- [ ] Read both: `|val_stored - logged_acq_value| <= 1e-6 * max(1, |logged|)` on the GPU and `<= 1e-4` relative on the CPU (the cross-check that the rebuilt model is the run's); `reproduced` rate on each device; seconds per replay on the CPU. Record in the ledger. **Gate GB:** if a CPU replay of a slow cell takes more than 15 minutes, cut the full array to seeds 0-4 before submitting (ruling in the ledger); the device of the full array stays CPU unless Quan answers Q2 otherwise.
- [ ] **[SUBMITS TO TRITON]** Full array 0-47.
- [ ] Check: 6 × 80 × 4 = 1,920 rows (fewer where a `dsp_map` iteration has no draws; counted); the `acq_value` cross-check holds on every row; run `acq_tables.py` and the Tier B figures (`displacement_by_group`, `pool_provenance`, `lbfgs_iterations`, `gradient_vs_relevance`) through `run_figures.sbatch`; `verdicts.csv` gains AQ-flat and AQ-act, each computed over all replays and over the reproduced ones. Bring back per D6.

### Task 11: `kernel_dim.py` (C1) and its job

Tests HP-K as the dimension grows; mirrors Figures 1 and 13.

**Interfaces:**

```python
DIMS = (10, 20, 50, 100, 200, 500, 1000); NS = (20, 100); ELL0 = (0.05, 0.1, 0.28, 0.5, 1.0, 2.0); REPS = 10; S_ACTIVE = 5
def potential_grad(cell_key, X, z, params: dict[str, np.ndarray]) -> dict[str, np.ndarray]
    # gradient of the cell's log posterior density (the NumPyro potential of its PyroModel) in unconstrained coordinates, per site
def offdiag_stats(K: np.ndarray, noise: float) -> dict[str, float]   # sd and mean of off-diagonal over mean diagonal, share below 1e-8, ig ratio
def kernel_dim_rows(cell_key, D, n, rep) -> list[dict]
```

Per (cell, D, n, rep): X is an n-point scrambled Sobol design, y the standardized noisy values of `make_family("aligned3", rep, D=D)`. Three hyperparameter settings, the same for every cell in its own native parameter: `dense` (all D coordinates at a common lengthscale `ell0` in `ELL0`, equal relevance: the setting of Figure 1), `sparse` (`S_ACTIVE` coordinates at `ell0` with equal relevance, the rest at 1e-4 of it), and `prior` (16 draws of `prior_draws`). Outputs per setting: `offdiag_stats`, and per site the mean absolute gradient and the share of components below 1e-12 in absolute value.

- [ ] Write the failing tests: `test_potential_grad_matches_finite_differences` (each cell, n = 8, D = 4, central differences, 1e-5 relative); `test_offdiag_of_identity`; `test_dense_product_lengthscale_collapses_with_D` (ell0 = 0.1: share below 1e-8 is 0 at D = 10 and above 0.99 at D = 1000, the collapse of the thesis's Eq. `corr-collapse`); `test_additive_amplitude_ratio_independent_of_D` (sparse setting, ell0 = 0.5: off-diagonal sd over mean diagonal within 0.03 of 0.346 at D = 10 and at D = 1000).
- [ ] Implement; `MECH`; commit; push; pull on Triton's worktree (`git -C $WRKDIR/saasbo-mechanism pull --ff-only`, its own branch).
- [ ] **[SUBMITS TO TRITON]** Smoke: `SMOKE=1 --array=0` (additive/amplitude, D in {10, 100}, n = 20, one repetition). Read: peak memory, seconds per gradient at D = 100; extrapolate to D = 1000 (the (n, n, D) arrays grow tenfold) and adjust `--mem` before the full step if the estimate exceeds 16 G.
- [ ] **[SUBMITS TO TRITON]** Full array 0-3; figures `kernel_dim_heatmap` (D against `ell0`, one panel per cell, gradient magnitude; the layout of Figure 1) and `offdiag_vs_D`. Cross-check: at D = 100 the `prior`-setting off-diagonal statistic of each cell lies within the range that Task 6's job found on the stored t = 20 fits.

### Task 12: `sobol_fits.py`, `ell_profile.py` (C2; not `profile.py`, which would shadow the standard library module that `cProfile` imports) and their jobs

Tests UD-ell away from the BO trajectory; mirrors Figures 6 and 7.

`sobol_fits.py` is a CLI around `experiments.identify.identify(objective, cell, n, seed, sobol_n=64)` (the Sobol-index readout is not read here) for `n` in (30, 60, 100, 200), the grid of the brief's SQ1; it writes `<out>/<family>/<cell>/seed##/n###.npz` (the retained draws, X, z) and one CSV row of diagnostics per fit. Families `aligned3` and `decoupled`, ten seeds, four cells: 320 fits. `ell_profile.py`, per fit, takes the retained draw of largest log joint density, picks the active coordinate of largest share and the first inactive coordinate, and evaluates along a 41-point log grid of that coordinate's lengthscale (amplitude cells: `kernel_ell` in [0.05, 20]; lengthscale cells: `kernel_inv_length_sq` in [1e-4, 1e2]) the three rows of Figure 7, data fit, complexity penalty and log prior, all else fixed.

**Interfaces:**

```python
def profile_rows(cell_key, X, z, draw: dict, j: int, grid: np.ndarray) -> list[dict]   # value, data_fit, penalty, log_prior
def flatness(rows) -> dict   # range over the grid of data_fit + penalty, and of log_prior
def lengthscale_vs_n_rows(fit_dir) -> list[dict]   # hyper.contraction_rows' readouts per (n, group), pooled over coordinates
```

- [ ] Write the failing tests: `test_profile_flat_when_amplitude_is_zero` (AA, `a_sq[j] = 0`: data_fit + penalty constant along `kernel_ell[j]` to 1e-10, the limiting statement of Section 4.9); `test_profile_varies_when_amplitude_is_large`; `test_mll_parts_sum_to_gaussian_logpdf` (data_fit + penalty - n/2 log 2π equals `scipy.stats.multivariate_normal.logpdf` to 1e-8); `test_sobol_fits_cli_dry_run_lists_320`.
- [ ] Implement; `MECH`; commit; push; pull on Triton.
- [ ] `sbatch --test-only` for the GPU header.
- [ ] **[SUBMITS TO TRITON]** Smoke, GPU: one fit (aligned3, additive/amplitude, seed 0, n = 30) and its profile. Read: fit seconds, compile seconds, diagnostics present, profile file complete.
- [ ] **[SUBMITS TO TRITON]** Full: `slurm/mech_sobol_fits.sbatch` array 0-7, then `run_profile.sbatch` with `--dependency=afterok`. Cross-check: the n = 200 fits' share of excluded fits per cell lies within 0.15 of the stored runs' share at t = 199 on the same family (the same sampler on a design of the same size). Figures `lengthscale_vs_n` and `profile_active_inactive`.

### Task 13: Whole-branch review, report, thesis draft

- [ ] Whole-branch review of `feat/mechanism-analyses` by a fresh reviewer given the brief and the diff, not this plan's conclusions.
- [ ] Final `report.py` run on Triton: `REPORT.md` opens with the verdict table, then one section per analysis with its table, figure, cross-check result and caveats (D3, D4, "draws are draws"). Bring back per D6.
- [ ] Draft `Quan_s_Thesis_Draft/results_mechanisms.tex`, a new file that is not `\input` anywhere: one Results subsection, "Relation to the Problems of High-dimensional Bayesian Optimization", which takes over the whole text of Section 4.9 (Q1). It opens with a sentence stating that the analyses are exploratory and outside the preregistered questions. Then, per problem of Section 2.3 and in 4.9's order, the derivation as 4.9 has it (Eqs. `methods-typical-cov`, `methods-acq-grad`, `methods-prior-variance` keep their labels, so existing references resolve), the expectation in 4.9's own words, and directly after it the readout, the number, the figure and the verdict. The expectations are not reworded to fit the outcome. Conventions of `results_section_v2.tex`: no run-in paragraph titles, "objective families", cell names AA, AL, PA, PL. A note at the top of the file lists what Quan has to do in `thesistemplate.tex` to complete the move (delete lines of `subsec:methods-problems`, repoint the two sentences of Results 5.7 that cite it); this plan edits neither file.
- [ ] Save the durable facts to AgentMemory (tag `Sparse_Additive_HDBO`) and the local memory file: branch, worktrees, output stamp, the verdicts.

---

## 3. Cost

| tier | jobs | estimate | basis |
|---|---|---|---|
| A | tables: 11 tasks × 2 CPU × under 0.5 h; information gain: 8 tasks × 4 CPU × under 2 h; figures | under 100 core-hours, CPU only | file counts measured; kernel time inferred |
| B | 24 slow tasks (AA, AL, PA) × 4 CPU × 40 replays × about 8 min, 24 fast tasks; GPU probe | 500 to 1,000 core-hours and about 1 GPU-hour | laptop pilot and in-loop GPU times; fixed by the smoke step |
| C1 | 4 tasks × 4 CPU × under 2 h | under 35 core-hours | inferred |
| C2 | 320 fits at about 1 to 2 minutes with compilation; profiles | 8 to 16 H200-hours and under 10 core-hours | in-loop `fit_wall_s` |

## 4. Tier D: costed, then dropped

Quan dropped Tier D on 2026-12-22 after seeing the cost. For the record: a dimension sweep (Aligned-3 at D in {25, 50, 200}, four cells, `dsp_map`, `sobol`, 5 seeds) about 800 GPU-hours unpacked; RAASP on and off (Aligned-10 and Decoupled, 5 seeds) about 500, and it needs a switch that `RunConfig` lacks, whose addition moves all 880 stored `config_hash` values unless it is left out of the hash at its default; an initial-design sweep (`n_init` in {10, 50}) about 1,000. Basis: measured per-run cost at D = 100 of AA 17.9, PA 16.5, AL 13.3, PL 2.5 GPU-hours, with acquisition growing about linearly in D. Claim SC therefore rests on regret against |S|, the gap to `oracle_S` and the information gain, and the text says that the dependence on d itself was not varied.

## 5. Decisions taken by Quan on 2026-12-22

- **Q1. Section 4.9.** The whole section, derivations and expectations, moves to Results; each expectation stands before its test (Task 13).
- **Q2. Tier B device.** CPU for the full array (8 families, 10 seeds, t in {20, 40, 100, 199}) plus the one-task GPU reproduction probe.
- **Q3. Return route.** rsync to the laptop worktree, commit there (D6). No commit on Triton.
- **Q4. Bencher.** All three views: unsplit as primary, Papenmeier's dominant/secondary rule on our `dsp_map` runs, `p_active` per cell. A4 is extended to the Bencher runs as the counterpart of Figure 19.
- **Q5. Tier C2.** Run as planned: 320 fits on Aligned-3 and Decoupled.
- **Q6. Unconverged amplitude cells.** Report every draw-based readout on the draws as they are, with `share_fits_ok`; no deeper-tree refits.
- **Q7. Text.** Follows from Q1: one new Results subsection, drafted as `results_mechanisms.tex`, merged by Quan.
- **Q8. Tier D.** Dropped (§4).
- **Q9. Commits.** Local commit per task on `feat/mechanism-analyses`; pushed at Tasks 7, 9, 11, 12.
- **Scope of the first execution.** Tasks 0-7, the push, the Triton worktree and the smoke jobs of Task 8 only. Every full submission waits for Quan.

## 6. Verification, end to end

1. Laptop: `MECH` and `REPLAY` green; `PART_A`, `PART_B`, `BIT`, `tests/test_layering.py` unchanged from Task 0's baseline.
2. Triton login node: `MECH` green in the worktree; `sbatch --test-only` accepted for every header.
3. Each job: smoke output read and recorded before the full submission; after it, the job's cross-check against a value the runs or the thesis tables already hold (Task 2: the October incumbent table and the zero share of `sobol`; Task 3: the shared initial design; Task 4: `tab:exp-diagnostics` and the final-regret table; Task 5: `coords.csv`'s `native_median`; Task 10: the logged `acq_value`; Task 12: the stored exclusion rates).
4. Run trees untouched: `git -C $WRKDIR/saasbo status --porcelain` empty and no file under either runs root newer than the stamp file, checked after every full job.
5. `inventory.csv`: 560 and 90 runs complete; every table's `n_runs` and `n_missing` add up to it.
