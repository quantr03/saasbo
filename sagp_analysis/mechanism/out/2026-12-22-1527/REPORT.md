These analyses are exploratory and outside the preregistered questions SQ1 to SQ3.

# Mechanism analyses: report on the output `2026-12-22-1527`

They ask whether the mechanisms that Section 4.9 of the thesis describes show up in the stored runs. No
verdict below alters a preregistered conclusion, and no p-value is confirmatory.

- **Seeds are the unit.** A run gives one number per cell of a table. Intervals are 95 % bootstrap
  intervals of the median over seeds, 10 per objective family and 5 per Bencher task, and are wide.
  Iterations of a run and draws of a fit are not independent replicates.
- **Draws are draws.** The hyperparameter readouts describe the draws the BO loop used, many of whose
  fits failed the convergence check. They are not a posterior, and are to be read beside
  `share_fits_ok`.

## Verdicts

The rules stand in the docstring of `report.py`. They were fixed before these tables were made, with one
exception. AQ-act's comparator was changed from PA to PL on 2026-12-22, after a whole-branch review found
that PA's kernel is not distance-based, which the claim's sentence requires. At that time replay records
existed for one objective and seed only (aligned3, seed 0): from smoke jobs, AA, PL, `dsp_map` and
`oracle_S` at two iterations, and from a GPU probe, AA at one to four iterations and PL at four by the time
the code was changed. The smoke records had been looked at before the change, the gradients at the stored
query of AA, PL and `dsp_map` included. The gradients at the starting points, which the rule reads, had not
been tabulated for more than that one objective, and the ratio of AA to PA could not be formed at all, PA
not having been replayed. No table of the replays over more than one objective existed. That review moved
no threshold. Until it, UD-prior was called supported because the earlier comparison exists; it reads no
number and is now not judged here.

The rules read the cell AA (`additive-amplitude`) on the synthetic families, and need at least 6 of the 8.
`value` is the median of the families' medians over seeds and `interval` the range of those medians, one
entry per part of the readout, or "none" for a single number; the intervals over seeds are in the table per
family below. The rules do not ask for a number of seeds, so each readout ends with the smallest one it
used. That every fit of AA is excluded (HP-S, and one of the two conditions of UD-samp), and that inactive
coordinates sit at the bounds in some runs (BD-inact), was known when the rules were written.

| claim | expectation | readout | value | interval | verdict | table | figure |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SC | The sparsity prior reduces the dependence on the dimension to a dependence on the number of active coordinates (assumed, not shown). | median log10 regret on aligned10 minus aligned3 at t = 199: at least 0.3 on 1, below 0.3 on 0 of 1 contrasts; largest over the iterations of the information gain over its ceiling: below 0.5 on 0, at least 0.5 on 8 of 8 families; every run has D = 100, so the dependence on d was not varied, and the first readout would be expected to hold for any method on a harder problem: the same difference for sobol 0.803 (smallest n_seeds 10); AA's log10 regret minus that of oracle_S, paired over seeds: aligned3 -1.167 [-2.275, -0.043] (n_seeds 10), aligned10 -1.157 [-1.331, -0.649] (n_seeds 10); iterations found: all 10; share_fits_ok 0.00; smallest n_seeds 10 | 2.104; 0.844 | none; 0.837 to 0.861 | not determined | size_contrast, infogain_by_t | regret_vs_size, infogain_ratio |
| HP-K | The kernel matrix stays far from diagonal in any dimension. | largest over the iterations of the information gain over its ceiling: below 0.5 on 0, above 0.9 on 0 of 8 families; iterations found: all 10; share_fits_ok 0.00; the rule reads D = 100 only; Tier C1 (exploratory, offline, hyperparameters set and not fitted, no condition), off-diagonal sd over mean diagonal at D = 10, 100, 1000 with ell0 = 0.5 and n = 100: additive-amplitude sparse 0.335, 0.334, 0.329; additive-amplitude dense 0.229, 0.0820, 0.0665; product-lengthscale sparse 0.150, 0.150, 0.145; product-lengthscale dense 0.0597, 1.90e-06, 1.42e-22; smallest n_seeds 10 | 0.844 | 0.837 to 0.861 | not determined | infogain_by_t | infogain_ratio |
| HP-S | The sampler's counterpart of a collapsed fit, a chain that does not mix, remains possible. | share of a run's fits excluded by the convergence check: above 0.5 on 8, below 0.05 on 0 of 8 families; smallest n_seeds 10 | 1.000 | 1.000 to 1.000 | supported | sampler_per_fit | sampler_by_iteration |
| AQ-flat | The acquisition gradient along a coordinate is proportional to its squared amplitude, so an inactive coordinate is inherited from the starting point. | share of the inactive coordinates the acquisition optimizer moved, mean over the replayed t: below 0.1 on 0, above 0.5 on 8 of 8 families; share of them moved onto a bound 0.525; over the reproduced replays alone 0.824 (8 families, smallest n_seeds 3); of AA's 320 replays 0.481 reproduced and 0.481 with some restart at the stored query; share_fits_ok 0.00; smallest n_seeds 10 | 0.783 | 0.739 to 0.868 | contradicted | acq_by_group (Tier B) | displacement_by_group (Tier B) |
| AQ-act | The acquisition surface is less flat in the active coordinates than under a distance-based kernel. | acquisition gradient per active coordinate at the starts, mean over the replayed t, AA over PL: at least 2.0 on 3, at most 1.0 on 3 of 8 families; the same ratio over PA 1.067 (8 families, smallest n_seeds 10), over dsp_map 5.787 (8 families, smallest n_seeds 10); over the reproduced replays alone 0.426 (8 families, smallest n_seeds 3); of AA's 320 replays 0.481 reproduced and 0.481 with some restart at the stored query; share_fits_ok 0.00; smallest n_seeds 10 | 1.189 | 0.119 to 4.815 | not determined | acq_by_group (Tier B) | gradient_vs_relevance (Tier B) |
| UD-ell | The lengthscale of an inactive coordinate is determined by its prior alone. | contraction of the inactive kernel_ell at t = 199: below 0.1 on 8, above 0.3 on 0 of 8 families; the larger of that contraction and the KS distance: below 0.1 on 8 of 8 families; active minus inactive contraction: at least 0.2 on 3 of 8 families; within_sd of the inactive kernel_ell median 1.278, 1.261 to 1.300 over 8 families, against the prior's 1.5: a chain that stayed near its starting values pools to their distribution, uniform on (-2, 2) in the log, and not to the prior, a contraction of about 0.39 that the data did not cause; contraction and ks of kernel_ell on model_inactive 0.073 and 0.021, on the objective's inactive set 0.062 and 0.022; share_fits_ok 0.00; Tier C2 (exploratory, fits on Sobol designs, no condition), kernel_ell of AA at n = 200, inactive against active: aligned3 within_contraction 0.275 against 0.954, ks 0.0240 against 0.506; decoupled within_contraction 0.311 against 0.940, ks 0.0304 against 0.392; range of data_fit + penalty along one such coordinate's lengthscale, inactive against active: aligned3 0.0904 against 337; decoupled 0.270 against 543; share that passed the convergence check: aligned3 0.00 of 10 fits, decoupled 0.00 of 10 fits; smallest n_seeds 10 | 0.062; 0.062; 0.010 | -0.033 to 0.100; 0.023 to 0.100; -1.298 to 0.802 | not determined | contraction_by_t | contraction |
| UD-prior | The hyperprior is a modeling assumption. | tested by the existing comparison of the two priors, not judged here | sagp_analysis/r2d2/2026-10-02-1420 |  | not determined | r2d2_pointer.json | none (the thesis's fig:exp-twin-over-t) |
| UD-samp | Directions that the data leave undetermined are demanding for the sampler. | share of a run's fits whose largest finite R-hat is a lengthscale's: at least 0.5 on 7, at most 0.2 on 0 of 8 families; share of a run's fits excluded by the convergence check: above 0.5 on 8 of 8 families; 100 of the 203 monitored statistics are lengthscales, so if all mixed equally badly the first share would be about 0.49; of AA's 14400 fits a share of 0.000 has no finite R-hat in any group, which lowers the first share, and 0.000 lacks one in some group; this locates the group that mixes worst and does not show that undetermined directions cause the failure; smallest n_seeds 10 | 0.539; 1.000 | 0.481 to 0.567; 1.000 to 1.000 | supported | sampler_per_fit | sampler_by_iteration |
| BD-act | The active coordinates have a preference for the boundary, present already in the prior. | share of the active, interior-optimum coordinates at exactly 0 or 1, all BO iterations: above 0.1 on 7, below 0.02 on 0 of 8 families; only the preference itself is read: "present already in the prior" is not measured by the boundary share; smallest n_seeds 10 | 0.362 | 0.090 to 0.624 | supported | boundary_per_run | boundary_by_iteration |
| BD-inact | The inactive coordinates are not moved. | share of the inactive coordinates at exactly 0 or 1, all BO iterations: below 0.02 on 0, above 0.1 on 8 of 8 families; smallest n_seeds 10 | 0.731 | 0.571 to 0.795 | contradicted | boundary_per_run | boundary_by_iteration, inheritance |
| BD-faces | The uncertainty at the boundary is resolved on the 2\|S\| faces, not at the 2^\|S\| vertices. | share of the 2\|S\| faces visited by t = 199: at least 0.9 on 3, below 0.5 on 0 of 8 families; share of the 2^\|S\| vertices visited: at most 0.5 on 8, above 0.5 on 0 of 8 families; with \|S\| = 10 (aligned10) the vertex condition cannot fail (180 queries, 1024 vertices), and elsewhere it fails only from more than 16 distinct vertices for \|S\| = 5 (interaction_g*), 32 for \|S\| = 6 (anti_aligned) and 128 for \|S\| = 8 (decoupled) among the 180 queries, so in every family but aligned3 the verdict rests mostly on the faces; smallest n_seeds 10 | 0.875; 0.055 | 0.833 to 1.000; 0.000 to 0.125 | not determined | faces_by_t | none |
| EXPL | The search is local in the active coordinates and like random search in the inactive ones. | tour length over that of random search at t = 199, active space: below 0.8 on 8, at least 1.0 on 0 of 8 families; the same, inactive space: within 0.8 to 1.2 on 4, outside 0.8 to 1.2 on 4 of 8 families; smallest n_seeds 10 | 0.333; 0.813 | 0.277 to 0.493; 0.692 to 0.965 | not determined | otsd_by_t | otsd_ratio |

### The numbers per family

The median over seeds and, where a table gives one, its interval over seeds.

| readout | aligned3 | aligned10 | anti_aligned | decoupled | interaction_g0.00 | interaction_g0.25 | interaction_g0.50 | interaction_g0.75 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| largest over the iterations of the information gain over its ceiling | 0.837 [0.822, 0.847] | 0.843 [0.825, 0.855] | 0.839 [0.822, 0.850] | 0.848 [0.840, 0.854] | 0.838 [0.832, 0.845] | 0.849 [0.837, 0.860] | 0.846 [0.833, 0.875] | 0.861 [0.835, 0.889] |
| share of a run's fits excluded by the convergence check | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| share of the inactive coordinates the acquisition optimizer moved, mean over the replayed t | 0.784 [0.716, 0.860] | 0.739 [0.714, 0.815] | 0.761 [0.736, 0.836] | 0.782 [0.734, 0.824] | 0.754 [0.688, 0.821] | 0.839 [0.775, 0.885] | 0.868 [0.824, 0.905] | 0.867 [0.822, 0.894] |
| acquisition gradient per active coordinate at the starts, mean over the replayed t, AA over PL | 2.949 | 1.205 | 2.755 | 4.815 | 1.174 | 0.422 | 0.279 | 0.119 |
| contraction of the inactive kernel_ell at t = 199 | 0.068 [0.052, 0.078] | 0.064 [0.049, 0.076] | 0.080 [0.059, 0.099] | 0.100 [0.061, 0.121] | 0.060 [0.033, 0.082] | 0.037 [-0.046, 0.104] | -0.028 [-0.057, 0.024] | -0.033 [-0.133, 0.062] |
| the larger of that contraction and the KS distance | 0.068 | 0.064 | 0.080 | 0.100 | 0.060 | 0.037 | 0.023 | 0.027 |
| active minus inactive contraction | 0.802 | 0.312 | 0.099 | -0.308 | 0.704 | -0.079 | -1.298 | -0.775 |
| share of a run's fits whose largest finite R-hat is a lengthscale's | 0.561 [0.550, 0.583] | 0.481 [0.464, 0.517] | 0.544 [0.494, 0.594] | 0.506 [0.464, 0.539] | 0.539 [0.522, 0.567] | 0.536 [0.500, 0.578] | 0.567 [0.547, 0.586] | 0.539 [0.517, 0.572] |
| share of the active, interior-optimum coordinates at exactly 0 or 1, all BO iterations | 0.090 [0.036, 0.300] | 0.399 [0.231, 0.607] | 0.350 [0.222, 0.393] | 0.374 [0.171, 0.505] | 0.296 [0.167, 0.429] | 0.319 [0.081, 0.456] | 0.624 [0.265, 0.811] | 0.529 [0.383, 0.847] |
| share of the inactive coordinates at exactly 0 or 1, all BO iterations | 0.772 [0.755, 0.806] | 0.735 [0.705, 0.776] | 0.727 [0.680, 0.793] | 0.743 [0.730, 0.769] | 0.795 [0.741, 0.824] | 0.660 [0.566, 0.719] | 0.571 [0.534, 0.695] | 0.581 [0.516, 0.612] |
| share of the 2\|S\| faces visited by t = 199 | 0.833 [0.667, 1.000] | 0.850 [0.850, 0.950] | 0.875 [0.833, 0.917] | 0.875 [0.844, 0.938] | 0.850 [0.750, 0.900] | 0.950 [0.900, 1.000] | 1.000 [0.900, 1.000] | 1.000 [1.000, 1.000] |
| share of the 2^\|S\| vertices visited | 0.125 [0.125, 0.250] | 0.000 [0.000, 0.002] | 0.023 [0.000, 0.039] | 0.004 [0.000, 0.006] | 0.047 [0.016, 0.094] | 0.062 [0.031, 0.078] | 0.078 [0.031, 0.156] | 0.078 [0.031, 0.156] |
| tour length over that of random search at t = 199, active space | 0.351 [0.332, 0.397] | 0.277 [0.247, 0.306] | 0.314 [0.280, 0.339] | 0.295 [0.274, 0.335] | 0.291 [0.266, 0.330] | 0.373 [0.357, 0.468] | 0.460 [0.401, 0.502] | 0.493 [0.458, 0.546] |
| the same, inactive space | 0.965 [0.938, 0.984] | 0.692 [0.669, 0.728] | 0.799 [0.741, 0.829] | 0.753 [0.698, 0.787] | 0.838 [0.787, 0.879] | 0.790 [0.775, 0.810] | 0.827 [0.812, 0.887] | 0.841 [0.791, 0.866] |

## Cross-checks

1 failed, 143 passed, 22 not applicable: a check that needs more runs than this output covers, or that is not one of pass or fail. Failures come first.

| result | check | scope | value | expected | tolerance | note |
| --- | --- | --- | --- | --- | --- | --- |
| FAILED | excluded_share_matches_stored_runs | aligned3/additive-lengthscale | 0.0 | 0.3 | 0.15 | share of excluded fits at n = 200 against the stored runs' at t = 199, whose points the acquisition chose; a fit that raised counts as excluded; ten fits give a share in steps of 0.1 |
| passed | runs_failed | aligned3 | 0 | 0 | 0 | runs refused on loading are not counted here but in inventory |
| passed | sobol_exact_share_zero | aligned3 | 0 | 0 | 0 | coordinates of BO queries at exactly 0 or 1, 10 runs |
| passed | otsd_shared_design | aligned3 | 0.0 | 0 | 1e-12 | largest spread over the methods of a seed, 10 seeds |
| passed | sobol_otsd_norm_below_one | aligned3 | 0.05956338336910267 | < 1 |  | largest at the last iteration, 10 runs |
| passed | native_median_matches_coords | aligned3/additive-amplitude/seed00/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | native_median_matches_coords | aligned3/additive-amplitude/seed01/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | native_median_matches_coords | aligned3/additive-amplitude/seed02/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | runs_failed | aligned3 | 0 | 0 | 0 | runs refused on loading are not counted here but in inventory |
| passed | kernel_diag_matches | aligned3/additive-amplitude/seed00/t100 | 2.220446049250313e-16 | 0 | 1e-10 | largest absolute error over the points |
| passed | infogain_linalg_failures | aligned3 | 0 | 0 | 0 |  |
| passed | runs_failed | aligned10 | 0 | 0 | 0 | runs refused on loading are not counted here but in inventory |
| passed | sobol_exact_share_zero | aligned10 | 0 | 0 | 0 | coordinates of BO queries at exactly 0 or 1, 10 runs |
| passed | otsd_shared_design | aligned10 | 0.0 | 0 | 1e-12 | largest spread over the methods of a seed, 10 seeds |
| passed | sobol_otsd_norm_below_one | aligned10 | 0.05956338336910267 | < 1 |  | largest at the last iteration, 10 runs |
| passed | native_median_matches_coords | aligned10/additive-amplitude/seed00/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | native_median_matches_coords | aligned10/additive-amplitude/seed01/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | native_median_matches_coords | aligned10/additive-amplitude/seed02/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | incumbent_share_aligned10 | aligned10/additive-amplitude | 0.5000000000000001 | 0.5 | 0.005 | mean over 10 of 10 seeds |
| passed | incumbent_share_aligned10 | aligned10/additive-lengthscale | 0.51 | 0.51 | 0.005 | mean over 10 of 10 seeds |
| passed | runs_failed | aligned10 | 0 | 0 | 0 | runs refused on loading are not counted here but in inventory |
| passed | kernel_diag_matches | aligned10/additive-amplitude/seed00/t100 | 3.1086244689504383e-15 | 0 | 1e-10 | largest absolute error over the points |
| passed | infogain_linalg_failures | aligned10 | 0 | 0 | 0 |  |
| passed | runs_failed | anti_aligned | 0 | 0 | 0 | runs refused on loading are not counted here but in inventory |
| passed | sobol_exact_share_zero | anti_aligned | 0 | 0 | 0 | coordinates of BO queries at exactly 0 or 1, 10 runs |
| passed | otsd_shared_design | anti_aligned | 0.0 | 0 | 1e-12 | largest spread over the methods of a seed, 10 seeds |
| passed | sobol_otsd_norm_below_one | anti_aligned | 0.05956338336910267 | < 1 |  | largest at the last iteration, 10 runs |
| passed | native_median_matches_coords | anti_aligned/additive-amplitude/seed00/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | native_median_matches_coords | anti_aligned/additive-amplitude/seed01/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | native_median_matches_coords | anti_aligned/additive-amplitude/seed02/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | runs_failed | anti_aligned | 0 | 0 | 0 | runs refused on loading are not counted here but in inventory |
| passed | kernel_diag_matches | anti_aligned/additive-amplitude/seed00/t100 | 1.8984813721090177e-14 | 0 | 1e-10 | largest absolute error over the points |
| passed | infogain_linalg_failures | anti_aligned | 0 | 0 | 0 |  |
| passed | runs_failed | decoupled | 0 | 0 | 0 | runs refused on loading are not counted here but in inventory |
| passed | sobol_exact_share_zero | decoupled | 0 | 0 | 0 | coordinates of BO queries at exactly 0 or 1, 10 runs |
| passed | otsd_shared_design | decoupled | 0.0 | 0 | 1e-12 | largest spread over the methods of a seed, 10 seeds |
| passed | sobol_otsd_norm_below_one | decoupled | 0.05956338336910267 | < 1 |  | largest at the last iteration, 10 runs |
| passed | native_median_matches_coords | decoupled/additive-amplitude/seed00/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | native_median_matches_coords | decoupled/additive-amplitude/seed01/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | native_median_matches_coords | decoupled/additive-amplitude/seed02/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | runs_failed | decoupled | 0 | 0 | 0 | runs refused on loading are not counted here but in inventory |
| passed | kernel_diag_matches | decoupled/additive-amplitude/seed00/t100 | 5.35682609381638e-15 | 0 | 1e-10 | largest absolute error over the points |
| passed | infogain_linalg_failures | decoupled | 0 | 0 | 0 |  |
| passed | runs_failed | interaction_g0.00 | 0 | 0 | 0 | runs refused on loading are not counted here but in inventory |
| passed | sobol_exact_share_zero | interaction_g0.00 | 0 | 0 | 0 | coordinates of BO queries at exactly 0 or 1, 10 runs |
| passed | otsd_shared_design | interaction_g0.00 | 0.0 | 0 | 1e-12 | largest spread over the methods of a seed, 10 seeds |
| passed | sobol_otsd_norm_below_one | interaction_g0.00 | 0.05956338336910267 | < 1 |  | largest at the last iteration, 10 runs |
| passed | native_median_matches_coords | interaction_g0.00/additive-amplitude/seed00/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | native_median_matches_coords | interaction_g0.00/additive-amplitude/seed01/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | native_median_matches_coords | interaction_g0.00/additive-amplitude/seed02/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | runs_failed | interaction_g0.00 | 0 | 0 | 0 | runs refused on loading are not counted here but in inventory |
| passed | kernel_diag_matches | interaction_g0.00/additive-amplitude/seed00/t100 | 5.051514762044462e-15 | 0 | 1e-10 | largest absolute error over the points |
| passed | infogain_linalg_failures | interaction_g0.00 | 0 | 0 | 0 |  |
| passed | runs_failed | interaction_g0.25 | 0 | 0 | 0 | runs refused on loading are not counted here but in inventory |
| passed | sobol_exact_share_zero | interaction_g0.25 | 0 | 0 | 0 | coordinates of BO queries at exactly 0 or 1, 10 runs |
| passed | otsd_shared_design | interaction_g0.25 | 0.0 | 0 | 1e-12 | largest spread over the methods of a seed, 10 seeds |
| passed | sobol_otsd_norm_below_one | interaction_g0.25 | 0.05956338336910267 | < 1 |  | largest at the last iteration, 10 runs |
| passed | native_median_matches_coords | interaction_g0.25/additive-amplitude/seed00/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | native_median_matches_coords | interaction_g0.25/additive-amplitude/seed01/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | native_median_matches_coords | interaction_g0.25/additive-amplitude/seed02/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | runs_failed | interaction_g0.25 | 0 | 0 | 0 | runs refused on loading are not counted here but in inventory |
| passed | kernel_diag_matches | interaction_g0.25/additive-amplitude/seed00/t100 | 4.996003610813204e-16 | 0 | 1e-10 | largest absolute error over the points |
| passed | infogain_linalg_failures | interaction_g0.25 | 0 | 0 | 0 |  |
| passed | runs_failed | interaction_g0.50 | 0 | 0 | 0 | runs refused on loading are not counted here but in inventory |
| passed | sobol_exact_share_zero | interaction_g0.50 | 0 | 0 | 0 | coordinates of BO queries at exactly 0 or 1, 10 runs |
| passed | otsd_shared_design | interaction_g0.50 | 0.0 | 0 | 1e-12 | largest spread over the methods of a seed, 10 seeds |
| passed | sobol_otsd_norm_below_one | interaction_g0.50 | 0.05956338336910267 | < 1 |  | largest at the last iteration, 10 runs |
| passed | native_median_matches_coords | interaction_g0.50/additive-amplitude/seed00/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | native_median_matches_coords | interaction_g0.50/additive-amplitude/seed01/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | native_median_matches_coords | interaction_g0.50/additive-amplitude/seed02/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | runs_failed | interaction_g0.50 | 0 | 0 | 0 | runs refused on loading are not counted here but in inventory |
| passed | kernel_diag_matches | interaction_g0.50/additive-amplitude/seed00/t100 | 1.4432899320127035e-15 | 0 | 1e-10 | largest absolute error over the points |
| passed | infogain_linalg_failures | interaction_g0.50 | 0 | 0 | 0 |  |
| passed | runs_failed | interaction_g0.75 | 0 | 0 | 0 | runs refused on loading are not counted here but in inventory |
| passed | sobol_exact_share_zero | interaction_g0.75 | 0 | 0 | 0 | coordinates of BO queries at exactly 0 or 1, 10 runs |
| passed | otsd_shared_design | interaction_g0.75 | 0.0 | 0 | 1e-12 | largest spread over the methods of a seed, 10 seeds |
| passed | sobol_otsd_norm_below_one | interaction_g0.75 | 0.05956338336910267 | < 1 |  | largest at the last iteration, 10 runs |
| passed | native_median_matches_coords | interaction_g0.75/additive-amplitude/seed00/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | native_median_matches_coords | interaction_g0.75/additive-amplitude/seed01/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | native_median_matches_coords | interaction_g0.75/additive-amplitude/seed02/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | runs_failed | interaction_g0.75 | 0 | 0 | 0 | runs refused on loading are not counted here but in inventory |
| passed | kernel_diag_matches | interaction_g0.75/additive-amplitude/seed00/t100 | 8.43769498715119e-15 | 0 | 1e-10 | largest absolute error over the points |
| passed | infogain_linalg_failures | interaction_g0.75 | 0 | 0 | 0 |  |
| passed | runs_failed | rover | 0 | 0 | 0 | runs refused on loading are not counted here but in inventory |
| passed | sobol_exact_share_zero | rover | 0 | 0 | 0 | coordinates of BO queries at exactly 0 or 1, 5 runs |
| passed | otsd_shared_design | rover | 0.0 | 0 | 1e-12 | largest spread over the methods of a seed, 5 seeds |
| passed | sobol_otsd_norm_below_one | rover | 0.05919466617752554 | < 1 |  | largest at the last iteration, 5 runs |
| passed | native_median_matches_coords | rover/additive-amplitude/seed00/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | native_median_matches_coords | rover/additive-amplitude/seed01/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | native_median_matches_coords | rover/additive-amplitude/seed02/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | runs_failed | mopta08 | 0 | 0 | 0 | runs refused on loading are not counted here but in inventory |
| passed | sobol_exact_share_zero | mopta08 | 0 | 0 | 0 | coordinates of BO queries at exactly 0 or 1, 5 runs |
| passed | otsd_shared_design | mopta08 | 0.0 | 0 | 1e-12 | largest spread over the methods of a seed, 5 seeds |
| passed | sobol_otsd_norm_below_one | mopta08 | 0.0596518401530676 | < 1 |  | largest at the last iteration, 5 runs |
| passed | native_median_matches_coords | mopta08/additive-amplitude/seed00/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | native_median_matches_coords | mopta08/additive-amplitude/seed01/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | native_median_matches_coords | mopta08/additive-amplitude/seed02/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | runs_failed | lasso-dna | 0 | 0 | 0 | runs refused on loading are not counted here but in inventory |
| passed | sobol_exact_share_zero | lasso-dna | 0 | 0 | 0 | coordinates of BO queries at exactly 0 or 1, 5 runs |
| passed | otsd_shared_design | lasso-dna | 0.0 | 0 | 1e-12 | largest spread over the methods of a seed, 5 seeds |
| passed | sobol_otsd_norm_below_one | lasso-dna | 0.05941534171752665 | < 1 |  | largest at the last iteration, 5 runs |
| passed | native_median_matches_coords | lasso-dna/additive-amplitude/seed00/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | native_median_matches_coords | lasso-dna/additive-amplitude/seed01/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | native_median_matches_coords | lasso-dna/additive-amplitude/seed02/t100 | 0.0 | 0 | 1e-09 | largest relative error over the coordinates |
| passed | diagnostics_table | additive-amplitude/share_excluded | 1.0 | 1.0 | 0.0005 | 14400 fits; judged if both cells have 14400 |
| passed | diagnostics_table | additive-amplitude/median_r_hat_max | 1.5108328042475518 | 1.511 | 0.0005 | 14400 fits; judged if both cells have 14400 |
| passed | diagnostics_table | additive-amplitude/median_n_eff_min | 5.862788379016315 | 5.9 | 0.05 | 14400 fits; judged if both cells have 14400 |
| passed | diagnostics_table | additive-amplitude/share_at_cap | 0.9972222222222222 | 0.997 | 0.0005 | 14400 fits; judged if both cells have 14400 |
| passed | diagnostics_table | product-lengthscale/share_excluded | 0.5117361111111111 | 0.512 | 0.0005 | 14400 fits; judged if both cells have 14400 |
| passed | diagnostics_table | product-lengthscale/median_r_hat_max | 1.0949724478894727 | 1.095 | 0.0005 | 14400 fits; judged if both cells have 14400 |
| passed | diagnostics_table | product-lengthscale/median_n_eff_min | 23.938486431372695 | 23.9 | 0.05 | 14400 fits; judged if both cells have 14400 |
| passed | diagnostics_table | product-lengthscale/share_at_cap | 0.949375 | 0.949 | 0.0005 | 14400 fits; judged if both cells have 14400 |
| passed | final_regret_table | aligned3/additive-amplitude | 0.0003 | 0.0003 | 0.005 relative | median over 10 of 10 seeds, to four decimals |
| passed | final_regret_table | aligned3/additive-lengthscale | 0.0002 | 0.0002 | 0.005 relative | median over 10 of 10 seeds, to four decimals |
| passed | final_regret_table | aligned3/product-amplitude | 0.0001 | 0.0001 | 0.005 relative | median over 10 of 10 seeds, to four decimals |
| passed | final_regret_table | aligned3/product-lengthscale | 0.0012 | 0.0012 | 0.005 relative | median over 10 of 10 seeds, to four decimals |
| passed | final_regret_table | aligned3/dsp_map | 0.0004 | 0.0004 | 0.005 relative | median over 10 of 10 seeds, to four decimals |
| passed | final_regret_table | aligned3/oracle_S | 0.0033 | 0.0033 | 0.005 relative | median over 10 of 10 seeds, to four decimals |
| passed | final_regret_table | aligned3/sobol | 0.3591 | 0.3591 | 0.005 relative | median over 10 of 10 seeds, to four decimals |
| passed | final_regret_table | aligned10/additive-amplitude | 0.0273 | 0.0273 | 0.005 relative | median over 10 of 10 seeds, to four decimals |
| passed | final_regret_table | aligned10/additive-lengthscale | 0.0323 | 0.0323 | 0.005 relative | median over 10 of 10 seeds, to four decimals |
| passed | final_regret_table | aligned10/product-amplitude | 0.0653 | 0.0653 | 0.005 relative | median over 10 of 10 seeds, to four decimals |
| passed | final_regret_table | aligned10/product-lengthscale | 0.2887 | 0.2887 | 0.005 relative | median over 10 of 10 seeds, to four decimals |
| passed | final_regret_table | aligned10/dsp_map | 0.2815 | 0.2815 | 0.005 relative | median over 10 of 10 seeds, to four decimals |
| passed | final_regret_table | aligned10/oracle_S | 0.4291 | 0.4291 | 0.005 relative | median over 10 of 10 seeds, to four decimals |
| passed | final_regret_table | aligned10/sobol | 2.2773 | 2.2773 | 0.005 relative | median over 10 of 10 seeds, to four decimals |
| passed | inventory_complete | synthetic | 560 | 560 | 0 | 560 complete of the 560 runs this merge covers |
| passed | inventory_complete | bencher | 90 | 90 | 0 | 90 complete of the 90 runs this merge covers |
| passed | acq_value_matches_log | same device | 1.787543598753347e-10 | 0 | 1e-06 | largest over 967 replays, at aligned3/oracle_S/seed01/t199; difference relative to max(1, \|logged value\|); 0 replays without a finite logged value left out |
| passed | acq_value_matches_log | another device | 4.1138376772290995e-12 | 0 | 0.0001 | largest over 949 replays, at aligned3/product-lengthscale/seed01/t199; difference relative to max(1, \|logged value\|); 0 replays without a finite logged value left out |
| passed | replays_found | all | 1916 | 1916 | 0 | 4 t not expected, as the run's fit raised |
| passed | gradient_identity | all | 9.611936863587892e-12 | 0 | 1e-08 | largest over 1916 replays, at interaction_g0.75/additive-amplitude/seed00/t199; the draws' weighted gradients against their sum, relative to the largest gradient |
| passed | oracle_gradient_zero_off_S | oracle_S | 0.0 | 0 | 0 | largest over 320 replays, at aligned3/oracle_S/seed00/t20; absolute gradient at the stored query outside S |
| passed | dense_collapse | product-lengthscale/dense/ell0=0.1/D1000/n100 | 1.0 | above 0.99 |  | share of off-diagonal entries below 1e-8 of the mean diagonal |
| passed | additive_ratio_flat_in_D | additive-amplitude/sparse/ell0=0.5/D10/n100 | 0.33450969111286577 | 0.346 | 0.03 | off-diagonal sd over mean diagonal against sqrt(0.60 / 5) |
| passed | additive_ratio_flat_in_D | additive-amplitude/sparse/ell0=0.5/D1000/n100 | 0.32851945392443227 | 0.346 | 0.03 | off-diagonal sd over mean diagonal against sqrt(0.60 / 5) |
| passed | fits_found | all | 320 | 320 | 0 | fits with a row and an npz |
| passed | excluded_share_matches_stored_runs | aligned3/additive-amplitude | 1.0 | 1.0 | 0.15 | share of excluded fits at n = 200 against the stored runs' at t = 199, whose points the acquisition chose; a fit that raised counts as excluded; ten fits give a share in steps of 0.1 |
| passed | excluded_share_matches_stored_runs | aligned3/product-amplitude | 1.0 | 1.0 | 0.15 | share of excluded fits at n = 200 against the stored runs' at t = 199, whose points the acquisition chose; a fit that raised counts as excluded; ten fits give a share in steps of 0.1 |
| passed | excluded_share_matches_stored_runs | aligned3/product-lengthscale | 0.1 | 0.2 | 0.15 | share of excluded fits at n = 200 against the stored runs' at t = 199, whose points the acquisition chose; a fit that raised counts as excluded; ten fits give a share in steps of 0.1 |
| passed | excluded_share_matches_stored_runs | decoupled/additive-amplitude | 1.0 | 1.0 | 0.15 | share of excluded fits at n = 200 against the stored runs' at t = 199, whose points the acquisition chose; a fit that raised counts as excluded; ten fits give a share in steps of 0.1 |
| passed | excluded_share_matches_stored_runs | decoupled/additive-lengthscale | 0.6 | 0.6 | 0.15 | share of excluded fits at n = 200 against the stored runs' at t = 199, whose points the acquisition chose; a fit that raised counts as excluded; ten fits give a share in steps of 0.1 |
| passed | excluded_share_matches_stored_runs | decoupled/product-amplitude | 1.0 | 1.0 | 0.15 | share of excluded fits at n = 200 against the stored runs' at t = 199, whose points the acquisition chose; a fit that raised counts as excluded; ten fits give a share in steps of 0.1 |
| passed | excluded_share_matches_stored_runs | decoupled/product-lengthscale | 0.6 | 0.6 | 0.15 | share of excluded fits at n = 200 against the stored runs' at t = 199, whose points the acquisition chose; a fit that raised counts as excluded; ten fits give a share in steps of 0.1 |
| not applicable | lead_inactive_exact_share | aligned3/additive-amplitude | 0.7723940435280643 | 0.75-0.78 |  | median over 10 seeds, all BO rows; expected is the laptop lead, and a disagreement is a finding |
| not applicable | lead_inactive_exact_share | aligned3/additive-lengthscale | 0.9672394043528064 | 0.96 |  | median over 10 seeds, all BO rows; expected is the laptop lead, and a disagreement is a finding |
| not applicable | lead_inactive_exact_share | aligned3/product-amplitude | 0.8376575028636886 | 0.82-0.85 |  | median over 10 seeds, all BO rows; expected is the laptop lead, and a disagreement is a finding |
| not applicable | lead_inactive_exact_share | aligned3/product-lengthscale | 0.9728808705612829 | 0.78-0.96 |  | median over 10 seeds, all BO rows; expected is the laptop lead, and a disagreement is a finding |
| not applicable | lead_inactive_exact_share | aligned3/dsp_map | 0.3233390607101947 | 0.25-0.30 |  | median over 10 seeds, all BO rows; expected is the laptop lead, and a disagreement is a finding |
| not applicable | lead_inactive_exact_share | aligned3/oracle_S | 0.0 | 0.00 |  | median over 10 seeds, all BO rows; expected is the laptop lead, and a disagreement is a finding |
| not applicable | lead_inactive_exact_share | aligned3/sobol | 0.0 | 0.00 |  | median over 10 seeds, all BO rows; expected is the laptop lead, and a disagreement is a finding |
| not applicable | lead_inactive_exact_share | decoupled/additive-amplitude | 0.742602657004831 | 0.75-0.78 |  | median over 10 seeds, all BO rows; expected is the laptop lead, and a disagreement is a finding |
| not applicable | lead_inactive_exact_share | decoupled/additive-lengthscale | 0.9683876811594203 | 0.96 |  | median over 10 seeds, all BO rows; expected is the laptop lead, and a disagreement is a finding |
| not applicable | lead_inactive_exact_share | decoupled/product-amplitude | 0.846286231884058 | 0.82-0.85 |  | median over 10 seeds, all BO rows; expected is the laptop lead, and a disagreement is a finding |
| not applicable | lead_inactive_exact_share | decoupled/product-lengthscale | 0.7885265700483093 | 0.78-0.96 |  | median over 10 seeds, all BO rows; expected is the laptop lead, and a disagreement is a finding |
| not applicable | lead_inactive_exact_share | decoupled/dsp_map | 0.2242451690821256 | 0.25-0.30 |  | median over 10 seeds, all BO rows; expected is the laptop lead, and a disagreement is a finding |
| not applicable | lead_inactive_exact_share | decoupled/oracle_S | 0.0 | 0.00 |  | median over 10 seeds, all BO rows; expected is the laptop lead, and a disagreement is a finding |
| not applicable | lead_inactive_exact_share | decoupled/sobol | 0.0 | 0.00 |  | median over 10 seeds, all BO rows; expected is the laptop lead, and a disagreement is a finding |
| not applicable | prior_offdiag_within_stored_range | additive-amplitude/D100/n20 | 0.2740549563253245 | 0.1766 to 0.3219 |  | exploratory and informational, not an identity, so not judged: the stored fits are conditioned on data and the prior draws are not; expected is the range of the 80 stored fits at t = 20, all families |
| not applicable | prior_offdiag_within_stored_range | additive-lengthscale/D100/n20 | 0.20585909626260585 | 0.2359 to 0.3719 |  | exploratory and informational, not an identity, so not judged: the stored fits are conditioned on data and the prior draws are not; expected is the range of the 80 stored fits at t = 20, all families |
| not applicable | prior_offdiag_within_stored_range | product-amplitude/D100/n20 | 0.020336573406028964 | 0.05778 to 0.1031 |  | exploratory and informational, not an identity, so not judged: the stored fits are conditioned on data and the prior draws are not; expected is the range of the 80 stored fits at t = 20, all families |
| not applicable | prior_offdiag_within_stored_range | product-lengthscale/D100/n20 | 0.0445197917466743 | 0.01319 to 0.08226 |  | exploratory and informational, not an identity, so not judged: the stored fits are conditioned on data and the prior draws are not; expected is the range of the 80 stored fits at t = 20, all families |
| not applicable | prior_draws_not_finite | additive-amplitude | 0 |  |  | of 2240 prior draws; the kernel matrix overflows or has no factorization in floating point, and the draw is left out of the medians of the quantities concerned |
| not applicable | prior_draws_not_finite | additive-lengthscale | 0 |  |  | of 2240 prior draws; the kernel matrix overflows or has no factorization in floating point, and the draw is left out of the medians of the quantities concerned |
| not applicable | prior_draws_not_finite | product-amplitude | 0 |  |  | of 2240 prior draws; the kernel matrix overflows or has no factorization in floating point, and the draw is left out of the medians of the quantities concerned |
| not applicable | prior_draws_not_finite | product-lengthscale | 0 |  |  | of 2240 prior draws; the kernel matrix overflows or has no factorization in floating point, and the draw is left out of the medians of the quantities concerned |

## Inventory

| runs | expected | found | complete |
| --- | --- | --- | --- |
| synthetic | 560 | 560 | 560 |
| bencher | 90 | 90 | 90 |

## Boundary, inheritance and faces (A1)

A preference for the boundary is read only on `active_opt_interior`: where the optimum itself is at a bound, a query there may be right. On the Bencher tasks the dominant/secondary split is defined from where the best points sit on the border. A boundary share split that way is circular and is to be read only beside the unsplit share.

- `tables/boundary_by_t.csv`: Exploratory. Share of a group's coordinates at 0 or 1, to within band, at each iteration. On the Bencher tasks no active set is known. The dominant/secondary split is defined from where the best points of dsp_map sit on the border, so a share split that way is circular and is shown only beside the unsplit share (group all). The rows of model_active and model_inactive depend on the draws the loop used, through p_active, unlike those of the objective's own groups. The share of a cell's fits that passed the convergence check is, on the synthetic families, 1 minus share_excluded in sampler_all_fits.
- `tables/boundary_per_run.csv`: Exploratory. The same shares per run, averaged over the n_iterations of a bin in which the group is not empty. On the Bencher tasks no active set is known. The dominant/secondary split is defined from where the best points of dsp_map sit on the border, so a share split that way is circular and is shown only beside the unsplit share (group all). The rows of model_active and model_inactive depend on the draws the loop used, through p_active, unlike those of the objective's own groups. The share of a cell's fits that passed the convergence check is, on the synthetic families, 1 minus share_excluded in sampler_all_fits.
- `tables/inheritance_by_bin.csv`: Exploratory. Shares of a group's coordinates by their relation to the query's parent. share_equal is the sum of share_equal_interior and share_equal_bound, and only share_equal_interior is evidence of inheritance: points pushed to the bounds agree there by chance. With D = 100 and t from 100, independent made-up queries with 80 % of their coordinates at a random bound have share_equal 0.43, and with 95 % 0.58, all of it at the bounds. On the Bencher tasks no active set is known. The dominant/secondary split is defined from where the best points of dsp_map sit on the border, so the shares at the bounds split that way are circular. The rows of model_active and model_inactive depend on the draws the loop used, through p_active, unlike those of the objective's own groups. The share of a cell's fits that passed the convergence check is, on the synthetic families, 1 minus share_excluded in sampler_all_fits.
- `tables/faces_by_t.csv`: Exploratory. Faces and vertices of the box of active coordinates visited by the BO queries up to t.
- `tables/dominant.csv`: Exploratory. On the Bencher tasks no active set is known. The dominant/secondary split is defined from where the best points of dsp_map sit on the border; one row per coordinate, with the flag of each seed.
- Figures, each drawn if its table is there: `figures/boundary_by_iteration`, `figures/boundary_bencher`, `figures/inheritance`.

## Exploration (A2)

The tour covers all evaluated points, the shared initial design included, so the ratio to random search starts at 1.

- `tables/otsd_by_t.csv`: Exploratory. Observation traveling salesman distance of the points up to t, and its ratio to the sobol run of the same seed. The model spaces use the method's own mask at the last iteration, for the sobol run too. The rows of model_active and model_inactive depend on the draws the loop used, through p_active, unlike those of the objective's own groups. The share of a cell's fits that passed the convergence check is, on the synthetic families, 1 minus share_excluded in sampler_all_fits.
- Figures, each drawn if its table is there: `figures/otsd_ratio`, `figures/otsd_bencher`.

## Sampler (A3)

Only the mean number of steps per fit was stored, so the share of saturated transitions is bounded and not known. The verdict of UD-samp rests on which parameter group has the largest R-hat. That locates the group that mixes worst, and does not show that undetermined directions cause the failure. `sampler_all_fits` pools the fits and is a description, not an inference over seeds.

- `tables/sampler_by_bin.csv`: Exploratory. The sampler's state per bin of iterations.
- `tables/sampler_per_fit.csv`: Exploratory. The sampler's state in each fit of the four cells.
- `tables/sampler_all_fits.csv`: Exploratory. All fits of a cell pooled, on the synthetic families: a description of the fits, not an inference over seeds.
- Figures, each drawn if its table is there: `figures/sampler_by_iteration`.

## Hyperparameters (A4)

The draws are read as they are, with `share_fits_ok`. On `model_active` and `model_inactive` only `kernel_ell` is compared with its prior: these groups threshold the cell's own local scales, so a contraction of those scales would measure the selection. The lengthscale cells therefore have no contraction there.

- `tables/trajectory_by_t.csv`: Exploratory. log10 of each site over a group's coordinates. The draws are those the loop used, not a posterior: read them beside share_fits_ok.
- `tables/contraction_by_t.csv`: Exploratory. The draws against the prior, on the log scale. The draws are those the loop used, not a posterior: read them beside share_fits_ok. The local scales are compared only on groups not defined from the same draws, because on model_active and model_inactive the comparison would measure the selection; the lengthscale cells therefore have no rows there.
- `tables/contraction_by_t_okfits.csv`: Exploratory. The table contraction_by_t again. Restricted to the fits that passed the convergence check. On the synthetic families the amplitude cells pass in none of their fits, so for them it is empty by the data.
- Figures, each drawn if its table is there: `figures/hyper_trajectories`, `figures/hyper_trajectories_bencher`, `figures/contraction`.

## The R2-D2 prior (A5)

The comparison of the half-Cauchy with the R2-D2 prior is neither repeated nor judged here. Where it was found, `tables/r2d2_pointer.json` names its files; without that file, UD-prior reads "table missing".

## Regret and problem size (A6)

Equal seeds of aligned3 and aligned10 are different functions, so that contrast is unpaired, and the families differ in more than the number of active coordinates. The p-values are not corrected.

- `tables/regret.csv`: Exploratory. log10 simple regret (z) per run; median_regret is the raw regret's median over the seeds, at the last iteration only.
- `tables/size_contrast.csv`: Exploratory, with p-values that are not corrected. Regret on aligned10 against aligned3, and against oracle_S.
- Figures, each drawn if its table is there: `figures/regret_vs_size`.

## Information gain (A6)

A ratio of 1 is a diagonal kernel matrix. The queries crowd together as a run proceeds, which alone lowers the ratio, and the runs have D = 100 only. The draws are those the loop used; read them with `share_fits_ok`.

- `tables/infogain_by_t.csv`: Exploratory. Information gain against its ceiling. The draws are those the loop used, not a posterior: read them beside share_fits_ok.
- `tables/infogain_per_fit.csv`: Exploratory. Information gain against its ceiling, one row per fit. The draws are those the loop used, not a posterior: read them beside share_fits_ok.
- `tables/infogain_by_t_okfits.csv`: Exploratory. The table infogain_by_t again. Restricted to the fits that passed the convergence check. On the synthetic families the amplitude cells pass in none of their fits, so for them it is empty by the data.
- Figures, each drawn if its table is there: `figures/infogain_ratio`.

## Acquisition optimizer (B)

Exploratory, and on the synthetic families only. A replay runs the acquisition optimizer again on the draws the loop used, not a posterior. Its pool, starts and ends are one draw of the optimizer's randomness, so statements about them are about the optimizer, and about the stored query only where the replay returned it (`reproduced`). The gradients at the stored query need no replay: they follow from the data and the draws.

- `tables/acq_by_group.csv`: Exploratory. What the acquisition optimizer did per coordinate group; at t = all, the mean over a run's replayed iterations. A replay re-runs the acquisition optimizer on the draws the loop used, not a posterior. Its pool, starts and ends are one draw of the optimizer's randomness, and speak of the stored query itself only where reproduced is 1. The gradients at the stored query need no replay: they follow from the data and the draws. The model of oracle_S has only the active coordinates, so off them its gradient and its relevance are 0 and its rank correlation is high by construction. The rows of model_active and model_inactive depend on the same draws, through p_active.
- `tables/acq_by_group_reproduced.csv`: Exploratory. The table acq_by_group again, over the replays that returned the stored query; n_seeds counts the runs with one. At t = all each run averages its own reproduced t, so two methods may average different t. A replay re-runs the acquisition optimizer on the draws the loop used, not a posterior. Its pool, starts and ends are one draw of the optimizer's randomness, and speak of the stored query itself only where reproduced is 1.
- `tables/acq_per_replay.csv`: Exploratory. One row per replayed iteration. A replay re-runs the acquisition optimizer on the draws the loop used, not a posterior. Its pool, starts and ends are one draw of the optimizer's randomness, and speak of the stored query itself only where reproduced is 1. reproduced_any says that some restart ended at the stored query, not that it was the one returned. The model of oracle_S has only the active coordinates, so off them its gradient and its relevance are 0 and its rank correlation is high by construction. code_commit is that of the replay, and may differ between rows if the array was resumed.
- Figures, each drawn if its table is there: `figures/displacement_by_group`, `figures/pool_provenance`, `figures/lbfgs_iterations`, `figures/gradient_vs_relevance`.

## Kernel and dimension (C1)

Exploratory, computed offline and not from the stored runs. The hyperparameters are set (`dense`, `sparse`) or prior draws (`prior`), never fitted, so nothing here says which setting the runs were in. The unit is the repetition, an objective and its design. The heatmap shows the gradient of the likelihood alone (`grad_lik_*`). That of the whole potential (`grad_abs_mean__*`) includes the prior, whose part for `kernel_ell` is log(ell0) / 1.5^2 at any D, so where it does not vanish the data need not inform the lengthscale. In `dense` and `sparse`, `product-amplitude` has a constant term that is not small against its diagonal, so its matrix is not diagonal there for a reason other than the one HP-K names. Where D exceeds n, the coordinates of a Sobol design are correlated, which keeps the additive kernels in `dense` further from diagonal than independent points would.

- `tables/kernel_dim_by_D.csv`: Exploratory. The table kernel_dim over the repetitions, which are the unit: ten objectives and designs per D. The prior rows summarize each repetition's median over its draws. dense, sparse and prior are settings of the hyperparameters, not fits: the prior rows are prior draws, conditioned on no data. The columns grad_lik_* are the gradient of the negative log marginal likelihood alone; its values below about 1e-30 are not accurate, and a 0 means no more than that. The lengthscale site is kernel_ell for the amplitude cells, and _kernel_inv_length_sq for the lengthscale cells: half the gradient in the log lengthscale, with the opposite sign. The columns grad_abs_mean__* and grad_share_below_1e-12__* are that of the whole potential NUTS uses, which includes the prior and so does not vanish where the data say nothing: the prior's part at any D is log(ell0) / 1.5^2 for kernel_ell and, for a local scale, 0 on the relevant and -1 on the other coordinates. Where D exceeds n the coordinates of a Sobol design are correlated, which keeps the additive kernels in the dense setting further from diagonal than on independent points.
- `tables/kernel_dim.csv`: Exploratory. The kernel matrix of each cell and the gradient of its potential against the dimension, computed offline, one row per setting. dense, sparse and prior are settings of the hyperparameters, not fits: the prior rows are prior draws, conditioned on no data. draw = median is the median over the draws for which a quantity is finite. The columns grad_lik_* are the gradient of the negative log marginal likelihood alone; its values below about 1e-30 are not accurate, and a 0 means no more than that. The lengthscale site is kernel_ell for the amplitude cells, and _kernel_inv_length_sq for the lengthscale cells: half the gradient in the log lengthscale, with the opposite sign. The columns grad_abs_mean__* and grad_share_below_1e-12__* are that of the whole potential NUTS uses, which includes the prior and so does not vanish where the data say nothing: the prior's part at any D is log(ell0) / 1.5^2 for kernel_ell and, for a local scale, 0 on the relevant and -1 on the other coordinates.
- Figures, each drawn if its table is there: `figures/kernel_dim_heatmap`, `figures/offdiag_vs_D`.

## Lengthscales on Sobol designs (C2)

Exploratory: new fits of the four cells with the loop's sampler settings, on Sobol designs instead of the points a run chose. The readouts describe the draws each fit kept, and are to be read beside `share_fits_ok`. A fit keeps 16 autocorrelated draws, so `within_contraction` is biased upward: read the contrast between the active and the inactive group. The profiles are conditional, one parameter moved with all others fixed at one kept draw, so a flat profile says that the data do not inform that parameter there, not everywhere. In the lengthscale cells the profiled parameter is also the coordinate's relevance.

- `tables/lengthscale_vs_n.csv`: Exploratory. The draws of a lengthscale or local scale against its prior, on the log scale, by the size n of the design. The draws are those the fits kept, on Sobol designs and not from the BO runs. share_fits_ok is the share of the fits behind a row that passed the convergence check. contraction, ks and shift pool the coordinates of a group, so the spread between coordinates counts there; within_contraction is 1 minus the variance over one coordinate's draws over that of the prior, median over the group's coordinates. A fit keeps 16 autocorrelated draws, so the variance within a coordinate is biased low and within_contraction high, by the same amount for every group as far as their chains are equally autocorrelated: read the contrast between the groups, not the level.
- `tables/profile_flatness_summary.csv`: Exploratory. The two ranges of profile_flatness over the seeds. The grid covers lengthscales of 0.05 to 20 in the amplitude cells and of 0.1 to 100 in the lengthscale cells, so a range over it compares the roles within a cell, not one cell with another. The draws are those the fits kept, on Sobol designs and not from the BO runs. share_fits_ok is the share of the fits behind a row that passed the convergence check. active is the roughest of the coordinates with the largest ground-truth share: the shortest true lengthscale, then the first index. The data determine it best, so it shows the most favourable case for identifying a lengthscale, and not a typical active coordinate. inactive is the first coordinate outside S. true_ell and true_share, where given, are the objective's own, and empty for inactive.
- `tables/profile_flatness.csv`: Exploratory. The range over the grid of data_fit + penalty and of log_prior, one row per profile of the table profile. own_* are the parameter's value in the profiled draw and the three parts there. The grid covers lengthscales of 0.05 to 20 in the amplitude cells and of 0.1 to 100 in the lengthscale cells, so a range over it compares the roles within a cell, not one cell with another. The draws are those the fits kept, on Sobol designs and not from the BO runs. share_fits_ok is the share of the fits behind a row that passed the convergence check. active is the roughest of the coordinates with the largest ground-truth share: the shortest true lengthscale, then the first index. The data determine it best, so it shows the most favourable case for identifying a lengthscale, and not a typical active coordinate. inactive is the first coordinate outside S. true_ell and true_share, where given, are the objective's own, and empty for inactive.
- `tables/profile.csv`: Exploratory. Data fit, complexity penalty and log prior along one coordinate's lengthscale parameter (kernel_ell, or kernel_inv_length_sq in the lengthscale cells), all else fixed at the fit's kept draw of largest log joint density. The grid covers lengthscales of 0.05 to 20 in the amplitude cells and of 0.1 to 100 in the lengthscale cells, so a range over it compares the roles within a cell, not one cell with another. The draws are those the fits kept, on Sobol designs and not from the BO runs. share_fits_ok is the share of the fits behind a row that passed the convergence check. active is the roughest of the coordinates with the largest ground-truth share: the shortest true lengthscale, then the first index. The data determine it best, so it shows the most favourable case for identifying a lengthscale, and not a typical active coordinate. inactive is the first coordinate outside S. true_ell and true_share, where given, are the objective's own, and empty for inactive.
- Figures, each drawn if its table is there: `figures/lengthscale_vs_n`, `figures/profile_active_inactive`.

The share of each method's replays that returned the stored query (`reproduced`), and that had some restart end there (`reproduced_any`), over all families and seeds (exploratory):

| method | replays | reproduced | reproduced_any |
| --- | --- | --- | --- |
| additive-amplitude | 320 | 0.481 | 0.481 |
| additive-lengthscale | 320 | 0.812 | 0.819 |
| product-amplitude | 320 | 0.575 | 0.578 |
| product-lengthscale | 320 | 0.803 | 0.803 |
| dsp_map | 316 | 0.475 | 0.487 |
| oracle_S | 320 | 0.878 | 0.966 |
