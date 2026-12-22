# Mechanism analyses for Section 4.9: brief

Quan's request of 2026-12-22, verbatim. His decisions on the open questions, taken the same day, are in §5 of `docs/superpowers/plans/2026-12-22-mechanism-analyses.md`.

---

Plan (do not implement) a set of mechanism analyses for my MSc thesis. Every analysis is to run as a Slurm job on Aalto Triton, not on the laptop. The output I want is an implementation plan saved under docs/superpowers/plans/, in the same form as the existing plans there, plus a short list of the decisions you need from me.

What this is for

Section 2.3 of the thesis draft (Quan_s_Thesis_Draft/thesistemplate.tex, "Problems of Bayesian Optimization in High-dimensional Settings") reviews four problems: sample complexity, gradient collapse (in hyperparameter fitting and in acquisition optimization), under-determined hyperparameters, and boundary over-exploration. Section 4.9 ("Relation to the Problems of High-dimensional Bayesian Optimization", label subsec:methods-problems) states what we expect for the sparse additive surrogate (cell AA) on each of them. Nothing in Results tests those expectations yet. I want a Results subsection that does, using diagnostics in the style of Papenmeier et al. 2025 (Research Context/paper/Papenmeier-UnderstandingHighDimensionalBayesianOptimization-2025.pdf; its Figures 1-7, 9, 10, 12, 13 and Appendix D Figures 19-21 are the reference analyses). Read both thesis sections and the paper before planning; the plan should name which claim of 4.9 each analysis tests and which paper figure it mirrors.

These analyses are exploratory. They are not part of the preregistered SQ1-SQ3 in the design brief and the plan and any text it proposes must say so. The brief's rule that nothing differs between cells applies to every diagnostic.

The analyses, in priority order

Tier A, existing runs only, no sampling:
1. Boundary fraction: the share of query coordinates at 0 or 1 (and within a band), per cell and iteration, split into active and inactive coordinates. Needs a control for where the true optimum sits in each active coordinate, because oracle_S also has about half of its active coordinates on the border.
2. Exploration via the observation travelling salesperson distance (OTSD), computed in the full space, projected on the active set S, and on its complement. Check how OTSD is defined and computed in the UAI 2025 paper (entry 30 in Research Context/research direction/high-dimensional-bo-papers.md).
3. Sampler health as the sampler's counterpart of vanishing MLL gradients: r_hat_max, n_eff_min, divergences and num_steps_mean per cell over iterations, including how often the tree depth saturates.
4. Hyperparameter trajectories and prior-to-posterior contraction for lengthscales and amplitudes (or inverse squared lengthscales), active against inactive. This tests the claim in 4.9 that the lengthscale of an inactive coordinate is determined by its prior alone.
5. The half-Cauchy against R2-D2 comparison (320 paired runs, already analysed) presented as evidence that the hyperprior is a modelling assumption. This may need no new computation, only a pointer to the existing tables.
6. For sample complexity: regret against |S| (Aligned-3 against Aligned-10), the gap to oracle_S, and the information gain 0.5 log det(I + K_n / sigma_n^2) under posterior draws against its ceiling for n independent observations.

Tier B, replay from saved posterior draws, no NUTS and no new BO runs: rebuild each cell's model at a few iterations from the saved draws and the checkpoint, rerun the acquisition optimizer with logging, and record per-coordinate displacement from start to end point, which part of the candidate pool the winner came from (Sobol, local perturbation, RAASP), the number of L-BFGS-B iterations, and the size of the LogEI gradient per coordinate against that coordinate's amplitude or inverse squared lengthscale. This is the direct test of Eq. methods-acq-grad.

Tier C, new offline computation: an analogue of Papenmeier's Figure 1 for the four kernels (gradient of the log posterior and off-diagonal kernel-matrix statistics as the dimension grows from 10 to 1000), which tests Eq. methods-typical-cov; and an analogue of Figures 6 and 7 (posterior of a lengthscale against n on Sobol designs, and a profile of the log posterior along one lengthscale, active against inactive).

Tier D, new BO runs (a dimension sweep, RAASP on and off, a sweep of the initial design size): cost these but treat them as optional. I will decide after seeing the cost.

The boundary-fraction and exploration analyses should also cover the four cells on the Bencher real tasks (Mopta08, Lasso-DNA, Rover), whose runs are on Triton under $WRKDIR/saasbo-bencher/runs_bencher and have not been copied to the laptop. Mopta08 and Lasso-DNA are the tasks of Papenmeier's Figures 20 and 21, so this is the most direct comparison with the paper. Those tasks have no ground-truth active set; say what replaces the active/inactive split there.

Execution on Triton

- Each analysis is a Slurm job (or an array where it divides naturally by family, cell or seed), with its sbatch script in the repo. The existing pattern to follow or improve on: sagp_analysis/latest/run_analysis.sbatch (an analysis job that reads the runs on Triton and writes tables, figures and a summary into its own dated directory) and slurm/r2d2_replay.sbatch (a replay job). The scripts under slurm/ and slurm/setup_triton.sh show the environment, the checkout at $WRKDIR/saasbo and the runs at $WRKDIR/saasbo/runs. Read them before proposing a layout.
- Triton's copy of the runs is the source of truth. The laptop's runs/ sits in a OneDrive folder and git reports many of its tracked files as modified, so nothing in the plan should read results from the laptop copy.
- For each job the plan gives the partition and account, time, memory, CPUs or GPU, the array layout, where output is written, and how the results get back to the laptop and into the thesis figures. Find out how the earlier analysis outputs came back and reuse that route.
- As far as I knew on 2026-12-14, only the aalto_users account can run my jobs, and the ELLIS GPU partition used in the autumn now rejects submissions. Verify with `sbatch --test-only` before fixing a partition in the plan. Tier A should need CPU only; say whether Tier B and C need a GPU or are fine on CPU.
- The checkout on Triton is shared with other sessions. The plan must not have anyone switch branches in $WRKDIR/saasbo; say how the analysis code reaches Triton (the Bencher work used a separate worktree, $WRKDIR/saasbo-bencher, for this reason). Jobs only read the run directories and never write into them; two processes writing to one run directory corrupt it.
- Each job gets a smoke step first: one family, one cell, one seed, a few minutes, with the full submission as a separate step that depends on the smoke output being checked. Mark every step that submits to the cluster so that it is visible in the plan.
- This planning session submits nothing. Read-only commands on Triton (ls, squeue, sacct, sbatch --test-only) are fine if you need them to get the facts right; ssh host triton.aalto.fi.

What I already know

- A run directory, <family>/<cell>/seedNN/, holds checkpoint.npz (X of shape 200 x 100, y, f), iterations.csv (one row per BO iteration with the query, regret and the NUTS diagnostics), coords.csv (per-coordinate readouts), manifest.json (active set S, f_star, the acquisition settings) and samples/tNNN.npz (16 thinned draws per fit). I checked the sample schema for additive-amplitude (a_sq, kernel_ell, kernel_tausq, noise, mean) and product-lengthscale (kernel_inv_length_sq, lengthscale, outputscale, noise, mean) on the laptop copy. I did not check the other cells, dsp_map, oracle_S, or the layout of the Bencher runs.
- experiments/replay.py exists and I have not read it. Find out whether Tier B can be built on it before proposing new code.
- A quick, unreviewed script on the laptop copy of Aligned-3 and Decoupled (10 seeds each) gave these shares of query coordinates exactly at 0 or 1. Inactive coordinates: AA 0.75-0.78, AL 0.96, PA 0.82-0.85, PL 0.78-0.96, DSP-MAP 0.25-0.30, oracle_S 0.00, Sobol 0.00. Active coordinates: 0.47-0.68 in the sparse cells and oracle_S, 0.33-0.38 for DSP-MAP. The share is already high in the first 40 queries. Section 4.9 expects inactive coordinates not to move, so this contradicts it. The cause is not established; my guess is a small but consistent gradient from draws in which the amplitude or inverse lengthscale is not negligible, followed by L-BFGS-B running to the bound. Treat these numbers as a lead to reproduce on Triton's copy, not as a result.
- In the same check the median distance from a query to its nearest earlier point, divided by sqrt(D), was 0.19-0.34 for the sparse cells against 0.365 for Sobol and 0.08-0.14 for DSP-MAP. A full-space OTSD would therefore read the sparse cells as close to random search, which is why the projection on S matters.

Where judgment is needed

- Every diagnostic in the paper assumes one isotropic or ARD lengthscale. Here the space divides into active and inactive coordinates, and a diagnostic that is not split that way mostly measures the inactive ones. Say for each analysis how the split is made, including for the interaction families, for dsp_map, which has no notion of an active set of its own, and for the Bencher tasks.
- Sixteen draws per fit is thin for anything distributional. Say what is pooled (seeds, neighbouring iterations) and what precision that gives.
- Tier B reruns an optimizer that draws random candidates. Say how the replay relates to the query the run actually made and what is and is not claimed from it.
- Whether Section 4.9 is revised or kept as written with the refutation reported in Results is my decision. Plan the analysis so that it reports either outcome, and list this as an open question.

Constraints

- Plan only. Do not implement, do not submit jobs, do not edit the thesis .tex files, and do not modify any run directory on the laptop or on Triton.
- Follow the repo's CLAUDE.md (Research Context first, the saasbo conda environment, the shared-worktree caution, the ledger conventions of the existing plans).
- New analysis code belongs beside the existing analysis code; look at sagp_analysis/ and experiments/ for the pattern, and at how the Results figures in Quan_s_Thesis_Draft/resources/results/ were produced, before choosing a layout.
- Each task in the plan needs a verification step that would catch a wrong number: a test on a constructed case with a known answer that runs on the laptop or a login node in seconds, and for the job itself a cross-check of one output against a value already logged in the runs.

What to hand back

The plan file, and in chat: the tasks in order with the Slurm resources and a rough core-hour or GPU-hour cost for each tier, anything in the list above that you found to be infeasible or already done, and the open questions for me. Mark what you verified by reading code, data or cluster state apart from what you inferred.

---

Later the same day, after the plan was approved, Quan lifted "plan only" for a first execution: Tasks 0-7 on the laptop, the push, the Triton worktree and the smoke jobs of Task 8. Full submissions still wait for him. The thesis .tex files stay untouched and no run directory is modified.
