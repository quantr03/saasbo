# sagp high-dimensional BO study, both prior families: narrative analysis

**Snapshot read:** `saasbo/sagp_analysis/r2d2/2026-10-02-1420` (the stage-4 snapshot, `r2d2/latest`), as of **2026-10-04 14:25 EEST**: 880/880 runs complete, 8 objective families x 11 methods x 10 seeds, 180 BO iterations each [K:inventory]. This narrative was written on 2026-10-05 and lives in `sagp_analysis/narrative/2026-10-05-1053/`. It supersedes `narrative/2026-09-12-1849`, which read 280 of these runs (4 families x 7 methods). The 600 runs that narrative did not have: the four half-Cauchy cells and the three references on `interaction_g0.00`, `interaction_g0.50`, `interaction_g0.75` and `anti_aligned` (the sagp2 runs, 280), and the R2-D2 twins of the four cells on all eight families (320 runs, the preregistered stage 4). Its own computations are `compute_labels.py`, `compute.py`, `compute_draws.py`, `compute3.py`, `compute4.py` and `figures.py`, run under Slurm (logs in `logs/`, outputs in `tables/` and `figures/`). Before relying on the committed snapshot, I reran its `analyze.py` on Triton with the package versions its README pins: 22 of its 34 tables come back byte-identical, 11 agree to within 8e-16 relative, and `inventory.csv` differs only in file modification times [K:rerun]; that rerun also supplies three of the figures, which the snapshot does not carry. My own pipeline reproduces the snapshot's per-run AP, active counts and final log regret to 1e-15 [K:selfcheck]. Every quantitative sentence carries a tag such as [L12] that resolves in `claims_ledger.csv` to a file, row and column.

**The answer in five points.**

1. *Structure.* The structure-matched cell still optimizes best, and the interaction sweep puts the end of the additive advantage well below the brief's prediction: in the lengthscale column the additive cell's lead is gone by an interaction share of about 0.07 (90 % seed bootstrap 0.03 to 0.14), and in the amplitude column there is no lead to lose, because product-amplitude ties the additive cells even at zero interaction [K:gstar, K:g0_cellcell].
2. *Parameterization.* The one effect that holds across all eight families is amplitude sparsity beating SAASBO's lengthscale sparsity *inside the product kernel*: product-amplitude minus product-lengthscale is a median -0.55 decades of final regret, negative in 7 of 8 families; inside the additive kernel the two parameterizations tie (median -0.0002) [K:within_pooled]. Product-amplitude is the best method of the eleven, pooled over all 80 objectives [K:pooled_rank].
3. *Prior family.* The preregistered null that R2-D2 changes nothing (PR3) fails: R2-D2 raises the final regret of every cell, by a median 0.36 to 0.51 decades, a factor of 2.3 to 3.2 [K:delta_pooled]. The deficit is negligible through t = 50, grows from there, and sits in the objectives where the half-Cauchy twin reached low regret [K:delta_t, K:delta_level]. The retained draws say why: the R2-D2 posterior leaves 55 to 72 % of its relevance on the inactive coordinates, against 0.1 to 2.4 % under half-Cauchy, and its Dirichlet allocation puts a prior mean of 0.05 on any five coordinates, a property the G0 calibration of the active count did not touch [K:fS_twin, K:prior_alloc].
4. *Identification.* Ranking the coordinates still works in every half-Cauchy cell on every family (pooled AP 0.87 to 0.97, median 1.0) and is worse under R2-D2 (0.69 to 0.90) [K:id_cell]. On `anti_aligned`, where share and roughness are reversed, the lengthscale cells order the active coordinates by roughness and the amplitude cells by share, the direction the brief's P1b predicts, but the amplitude cells fall short of its 0.8 bar [K:p1b_all6, K:p1b_r15].
5. *What looks wrong.* The R2-D2 additive-lengthscale cell declares 50 or more of 100 coordinates active in 28 % of its readouts, 92 % of them from fits that pass the convergence gate, so the all-active mode of the first narrative is a property of that kernel's posterior, not of a stuck chain [K:degen_r2]. The thresholded active-set rules need re-scoring in the right units before a paper uses them: converting the amplitude cells' shares into the labels' units recovers about two fifths of their missing recall at unchanged precision [K:rescore_amp].

**Labels.** *[observation]*: a number read from a table. *[inference]*: a conclusion that follows from several observations under stated assumptions. *[hypothesis]*: a mechanism consistent with the observations but not tested here. Confidence is stated where it is not obvious. Abbreviations: PL / AL / PA / AA = product-lengthscale (SAASBO) / additive-lengthscale / product-amplitude / additive-amplitude, the four half-Cauchy (HC) cells; a suffix -R2 marks a cell's R2-D2 twin. y = log10(max(r, 1e-8)) is the log final regret the preregistration uses; "decades" are units of y.

---

## What changed since the 2026-09-12 narrative

- *Holds, on more families.* Ranking works in every half-Cauchy cell (section 4); the amplitude cells never pass the convergence gate (section 5); oracle_S is a weak reference wherever the objective has no interactions (section 6b); the share threshold is applied in deflated units (section 4b); the additive cells invent a main effect on interaction objectives, now more often as the interaction share grows (section 4a).
- *Revised.* "Every cell beats sobol in every seed of every family" is now true for 26 of the 32 (family, half-Cauchy cell) pairs; the other six win 9 of 10 seeds [K:sobol_wins]. Claim 21 of the first narrative ("amplitude and lengthscale parameterizations do not differ") was right about the additive row and wrong about the product row: product-amplitude beats product-lengthscale at p <= 0.05 on five of eight families [K:within_family]. The all-active mode is not confined to aligned3: under half-Cauchy it also appears, rarely, on anti_aligned, decoupled and the two strongest interaction families, and under R2-D2 it is common [K:degen_hc, K:degen_r2]. The brief's oracle-versus-DSP headroom gate is met on the three interaction families with a nonzero interaction share and on no other [K:headroom].
- *New.* The interaction sweep and the brief's P3 (section 2c); anti_aligned and the brief's P1b (section 4c); the prior-family factor, the preregistered PR1 to PR4, where and when the R2-D2 deficit appears and what the prior does to the posterior (section 3); readouts re-scored in the labels' units (section 4b).

---

## 1. The question and the design

The design is the first narrative's, verified again against the code and the manifests, with one more prior family and four more objective families. D = 100, T = 200 evaluations with a shared 20-point scrambled-Sobol initial design per seed, observation noise sd 0.1, BoTorch's analytic LogEI optimized with 512 raw samples and 5 restarts; the 2x2 of cells crosses kernel structure (product or sum of centered one-dimensional Matern-5/2 factors) with the sparsity parameterization (half-Cauchy scale mixture on rho_i = 1/ell_i^2, SAASBO's, or on the normalized component variances a_sq_i at alpha = 0.0131 with a LogNormal(0, 1.5) prior on each ell_i); each fit is one NUTS chain, 512 warm-up and 256 draws thinned to 16, tree depth 6, labelled "excluded" when split-R-hat > 1.1, ESS < 16 or more than 5 divergences, but used either way, so regret is valid for every run [K:design]. The references are sobol, dsp_map (a MAP ARD Matern-5/2 under the dimension-scaled prior) and oracle_S (the same MAP GP restricted to the true active set).

**The eight families** [K:families]. aligned3 and aligned10 (equal shares, lengthscale 0.5); decoupled (8 active: shares 0.21 x4 and 0.04 x4 crossed with lengthscales 1.5 and 0.08); **anti_aligned** (6 active, shares 0.35, 0.25, 0.18, 0.12, 0.07, 0.03 paired with lengthscales 3.0, 0.5, 0.27, 0.18, 0.11, 0.06, so that the realized slope share g_i, the share of E[(f_i')^2], rises from 0.089 to 0.270 as the variance share falls [K:labels_anti]); and **the interaction sweep**: five active coordinates at lengthscale 0.5 plus two disjoint product pairs inside S that carry a share gamma = 0, 0.25, 0.5 or 0.75 of the variance, the main effects sharing the rest equally. At one seed the four sweep objectives have the same S, the same pairs and the same raw component shapes; only the shares move [K:sweep_design]. The seed is therefore the bootstrap cluster across gamma in section 2c.

**The prior family** [K:r2d2_prior]. Each half-Cauchy cell has an R2-D2 twin that differs only in the prior on its native coordinates: theta_i = omega phi_i with omega = R2 / (1 - R2), R2 ~ Beta(a, b), and shares phi ~ Dirichlet(k, ..., k), in the untied "reference" form through a Gaussian copula; theta_i is a_sq_i in the amplitude cells and rho_i / (RHO_EPS / ACTIVE_EPS) in the lengthscale cells, so that "theta_i > 0.02" means "active" in both columns. Gate G0 fixed (a, b, k) = (1.578, 0.804, 0.4994), alpha = kD = 49.9, so that the prior-predictive count of coordinates above the active cutoff has quartiles 14 / 37 / 61 against the half-Cauchy cells' 17 / 37 / 64; the sampler budget stayed at depth 6 for all eight cells after gate G2 failed for the amplitude cells [K:prereg]. The preregistration fixes the effects S (additive minus product), P (amplitude minus lengthscale), Delta_c (R2-D2 minus its half-Cauchy twin), dS and dP on y, a smallest effect of interest of 0.3 decades, and four predictions, PR1 to PR4 [K:prereg]. Every R2-D2 run's initial design and objective are bit-identical to its twin's, and every R2-D2 run ran one pair of prior-code blobs [K:sanity].

**Readouts** are as before: at the last readout (t = 199) the 100 coordinates are ranked by the cell's native median (rho_i or a_sq_i, higher = more active) or by sobol_hat, the first-order Sobol index of the posterior mean; AP is the average precision of that ranking; the thresholded rule is p_active > 0.5, the fraction of the 16 draws with share a_sq_i / (1 - noise) > 0.02 (amplitude cells) or rho_i > 0.152, i.e. ell_i < 2.56 (lengthscale cells) [K:readouts].

---

## 2. Optimization

Everything here is the paired final regret at t = 199 (regret = f_star - best_f, lower is better): medians over the 10 seeds of a family, two-sided Wilcoxon signed-rank tests over seeds on raw regret (the snapshot's `paired_wilcoxon_final_regret.csv`), and the preregistered effects on y. The verdict rule is the first narrative's: **SUPPORTED** = at least 9/10 seeds and p <= 0.01; **SUGGESTIVE** = the median favours the claim and (p <= 0.05 or at least 8/10 seeds) but not SUPPORTED; **NOT SUPPORTED** otherwise. With 10 seeds the smallest two-sided p is 0.002 (10/10); 9/10 gives a sign-test p of 0.021 and an exact 95 % interval on the win probability of [0.55, 1.00] [K:tenseed]. The snapshot runs 288 such tests (8 families x 2 prior families x 18), so about 14 are expected below 0.05 if nothing were real; the Holm column is reported and not applied [K:ntests].

![Final regret per seed](figures/final_regret_strip.png)

**Figure 1.** Final regret at t = 199 per seed (dots; diamonds are R2-D2 cells) and its median (bar), for the eleven methods in each of the eight families, log scale. From the stage-4 analysis (rerun on Triton).

*Interpretation.* Read each panel left to right: the four half-Cauchy cells, their four R2-D2 twins, then the references. In every family the half-Cauchy cells' median log regret sits below sobol's, by 0.38 (additive-amplitude at gamma = 0.5) to 3.5 decades (product-amplitude on aligned3) [K:fr_vs_sobol], and in the four families without interactions three of the four cells also sit below dsp_map and oracle_S; product-lengthscale is the exception. The R2-D2 diamonds sit above their twins in most panels, most visibly on aligned3 and on the interaction families with gamma = 0 and 0.25, where the half-Cauchy cells reach their lowest regrets. From gamma = 0.5 on, every cell's seeds spread over three to four decades, so a median there moves with one or two seeds; the paired tests and the effects below are what to read, not the bars alone.

![Regret curves](figures/regret_curves.png)

**Figure 2.** Median regret over the 10 seeds against iteration t (band: interquartile range), log scale; solid lines are half-Cauchy cells, dashed lines R2-D2 cells in their twin's colour, with the references. From the stage-4 analysis (rerun on Triton).

*Interpretation.* On aligned10, decoupled and anti_aligned the additive cells and product-amplitude leave dsp_map behind between t = 50 and t = 100, while product-lengthscale tracks it; their medians are still falling at t = 200, so the budget does not saturate them [K:fig_curves]. On the two strongest interaction families oracle_S drops sharply from about t = 75 and the product cells later, between t = 100 and 190, while the additive cells flatten: the structure effect of section 2c, appearing in time. The R2-D2 curves follow their twins' early descent and then flatten earlier; section 3b turns that impression into a number.

### 2a. The four families without interactions

**aligned3, aligned10, decoupled** are the first narrative's runs and its readings stand [K:fr_old3]: on aligned3 no cell is distinguishable from dsp_map (p >= 0.084), on aligned10 the additive cells lead (additive-amplitude 0.027, additive-lengthscale 0.032, product-amplitude 0.065, dsp_map 0.28, product-lengthscale 0.29, oracle_S 0.43), and on decoupled additive-amplitude leads (0.058) with product-lengthscale last of the cells (0.47).

**anti_aligned** (new). Additive-amplitude 0.056, product-amplitude 0.111, additive-lengthscale 0.115, dsp_map 0.255, oracle_S 0.269, product-lengthscale 0.302, sobol 1.44 [K:fr_anti]. Additive-amplitude beats dsp_map and oracle_S in 10/10 seeds (p = 0.002) and product-amplitude beats both in 9/10 (p = 0.0059) [K:anti_refs]; additive-lengthscale is not distinguishable from either (6/10, p = 0.13; 8/10, p = 0.105) [K:anti_refs]. Product-lengthscale loses to each of the other three cells (1/10, 0/10 and 1/10 seeds won; p <= 0.0039) and does not beat dsp_map (4/10) [K:anti_pl]. Across the five families without interactions (these four and gamma = 0), product-lengthscale is the last of the four cells every time [K:hc_rank].

### 2b. Structure and parameterization, cell by cell

The preregistered S and P each average two contrasts; split, they say different things.

![Within-column and within-row contrasts](figures/contrasts_by_family.png)

**Figure 3.** The four within-2x2 contrasts of the half-Cauchy cells per seed (dots) and per family (median, bar), in decades of final regret; negative favours the first-named cell. Grey band: +-0.3, the preregistered smallest effect of interest. Left of the vertical rule the four families without interactions, right of it the interaction sweep.

*Interpretation.* The two structure panels (left) differ: in the lengthscale column the additive cell wins clearly on every family without interactions and loses once interactions appear, whereas in the amplitude column the medians sit inside the grey band on those families and turn positive only with interactions. The product kernel therefore costs nothing much when it carries amplitude sparsity, and a lot when it carries lengthscale sparsity. The two parameterization panels (right) differ the same way: in the additive row amplitude and lengthscale sparsity tie on seven families, while in the product row amplitude sparsity wins on seven of eight, by 0.4 to 1.4 decades in median. The pooled main effects of the preregistration hide this, because they average a large effect with a null one.

- *Structure within the lengthscale column (AL - PL)*: -0.37 to -0.58 decades on the five families without interactions, then +1.03, +0.44 and +0.22 at gamma = 0.25, 0.5 and 0.75 [K:within_family].
- *Structure within the amplitude column (AA - PA)*: -0.03 to -0.11 on aligned10, anti_aligned and decoupled, +0.66 on aligned3 and +0.10 at gamma = 0, then +0.46, +0.25 and +2.05 [K:within_family]. On the additive objectives the product kernel with amplitude sparsity loses almost nothing to the additive one.
- *Parameterization within the product row (PA - PL)*: negative on 7 of 8 families and significant at p <= 0.05 on five (aligned10 -0.54, p = 0.049; anti_aligned -0.49, p = 0.002; decoupled -0.54, p = 0.0039; gamma = 0 -0.58, p = 0.0098; gamma = 0.75 -1.42, p = 0.0195); pooled over the 80 objectives the median is -0.55 and the mean -0.70 (95 % bootstrap -1.03 to -0.39) [K:within_family, K:within_pooled].
- *Parameterization within the additive row (AA - AL)*: pooled median -0.0002, mean -0.09 (95 % bootstrap -0.30 to +0.11); only decoupled differs (-0.42, 9/10, p = 0.0039) [K:within_family, K:within_pooled].

So the preregistered pooled P_HC = -0.34 (95 % bootstrap -0.585 to -0.214) is the average of a large product-row effect and a null additive-row effect, and the pooled S_HC = -0.009 is the average of opposite signs, additive better without interactions and product better with them [K:effects_pooled]. *[inference; confidence high]*

*Why product-amplitude, and why not product-lengthscale* *[inference, then hypothesis]*. The product-amplitude kernel prod_i (1 + a_sq_i kbar_i) expands into 1 + sum_i a_sq_i kbar_i plus terms of second and higher order in the a_sq; its first-order part is exactly the additive-amplitude kernel (plus a constant), so with small amplitudes it behaves as an additive model whose interaction terms are shrunk with the main effects and switched on when the data ask for them [K:kernels]. That explains why it ties the additive cells without interactions and wins with them. The ARD Matern of product-lengthscale has no additive part, and its half-Cauchy prior shrinks lengthscales it cannot pin down; the first narrative found that it then removes real coordinates (recall 0.53 on aligned10) *[hypothesis for the general case; the first narrative's evidence covers aligned10 and decoupled]*.

**The overall ranking** [K:pooled_rank]. Pooled over the 80 (family, seed) objectives, median y is product-amplitude -1.92, additive-amplitude -1.64, additive-lengthscale -1.50, oracle_S -1.27, product-lengthscale -1.21, then the R2-D2 cells (-1.18 to -0.41) and dsp_map (-0.58), with sobol at +0.19; product-amplitude also has the best mean rank within a seed, 3.09 of 11. It is among the two best half-Cauchy cells on 7 of 8 families (third on aligned10) [K:hc_rank].

**The brief's P2** ("the structure main effect exceeds the parameterization main effect on aligned objectives; a parameterization effect appears, if at all, on decoupled"). On aligned10 the structure effect is the larger, -0.43 against -0.19, both significant after Holm (0.0195 and 0.037); on aligned3 neither is significant [K:effects_family]. The second half fails: P_HC is negative on all eight families and significant after Holm on aligned10, anti_aligned and decoupled [K:effects_family].

### 2c. The interaction sweep: where the additive advantage ends (SQ3, P3)

![The interaction sweep](figures/interaction_sweep.png)

**Figure 4.** Top: the median log final regret of each cell and reference against the interaction share gamma, half-Cauchy cells (left) and R2-D2 cells (right). Bottom: the additive-minus-product contrast within each column (AL - PL, AA - PA), median over the 10 seeds with its 90 % seed-bootstrap band; the grey band is +-0.3.

*Interpretation.* Top left: product-amplitude stays at or near the bottom at every gamma, the additive cells climb above it from gamma = 0.25 on, and product-lengthscale is the best cell at gamma = 0.25 but not at 0.5 or 0.75. Bottom left: the lengthscale contrast (orange) starts below zero and crosses it before gamma = 0.25, while the amplitude contrast (yellow) starts above zero, so in that column there is no additive advantage to lose. Right column: under R2-D2 every cell climbs with gamma and ends near dsp_map, oracle_S beats every R2-D2 cell once interactions are present, and both contrasts stay within +-0.3 from gamma = 0.25 on, so under R2-D2 the structure barely matters once there are interactions. The bands are wide (10 seeds), so the crossing point is located only to within about +-0.06.

*[observation]* **gamma = 0.** Additive-lengthscale 0.0034, product-amplitude 0.0044, additive-amplitude 0.0047, product-lengthscale 0.012, oracle_S 0.032, dsp_map 0.089 [K:fr_g0]. Three cells beat oracle_S in 10/10 seeds (p = 0.002) [K:g0_oracle]; product-lengthscale trails each of them (2/10 seeds won in each pairing; p = 0.027, 0.0098 and 0.065), and the additive cells do not beat product-amplitude (5/10, p = 0.92; 4/10, p = 0.63) [K:g0_cellcell].
**gamma = 0.25** (the first narrative's interaction family): product-lengthscale 0.0007, product-amplitude 0.0013, oracle_S 0.012, additive-amplitude 0.017, additive-lengthscale 0.021 [K:fr_g25].
**gamma = 0.5.** Product-amplitude 0.031, product-lengthscale 0.036, oracle_S 0.041, additive-lengthscale 0.27, additive-amplitude 0.65, dsp_map 0.95 [K:fr_g50]. The product cells tie oracle_S (4/10, p = 0.81; 4/10, p = 0.65), and the additive cells no longer beat dsp_map (8/10, p = 0.19; 7/10, p = 0.32) [K:g50_tests].
**gamma = 0.75.** Product-amplitude 0.0083, oracle_S 0.016, product-lengthscale 0.12, additive-lengthscale 0.38, additive-amplitude 0.52, dsp_map 1.06 [K:fr_g75]. Product-amplitude beats every other cell (9/10, p = 0.049 against product-lengthscale; 9/10, p = 0.0098 against additive-lengthscale; 8/10, p = 0.027 against additive-amplitude) [K:g75_tests]. Four additive-amplitude runs and two additive-lengthscale runs end with regret above 1, against none for product-amplitude and oracle_S [K:lost].

*[observation]* **The crossing.** The median AL - PL contrast is -0.41, +1.03, +0.44, +0.22 at gamma = 0, 0.25, 0.5, 0.75, and the median AA - PA contrast +0.10, +0.46, +0.25, +2.05 [K:sweep_med]. By linear interpolation of the median, the lengthscale column's additive advantage vanishes at gamma* = 0.072 (90 % seed bootstrap 0.030 to 0.143); the amplitude column has no crossing, because its median is already above zero at gamma = 0 (and in 66 % of the bootstrap resamples) [K:gstar]. The additive cells beat dsp_map at gamma = 0 and 0.25 (8 or 9 of 10 seeds, p <= 0.014) but not at 0.75 (6/10) [K:sweep_dsp], and they beat oracle_S by 0.90 and 1.06 decades at gamma = 0 (10/10) but at no larger gamma [K:sweep_oracle].

*[inference]* **The brief's P3** (gamma* between 0.1 and 0.5 at T = 200, the same for both parameterizations) is not supported: in the lengthscale column gamma* sits below the predicted interval, though its bootstrap interval reaches 0.14, and in the amplitude column the additive cell never had an advantage at |S| = 5 for this budget. Caveat: the sweep has no gamma = 0.10 point (`interaction_g0.10` is defined but was not run), so gamma* is an interpolation across a gap of 0.25.

*[inference]* The additive cells' failure mode with interactions is the first narrative's projection argument at larger gamma. An additive model sees the interaction blocks as variance it cannot represent and partly assigns it to an invented main effect (section 4a), and its posterior mean's maximizer is the additive projection's, not f's.

---

## 3. The prior family: R2-D2 against half-Cauchy (Q6, PR1 to PR4)

### 3a. The preregistered predictions

*[observation]* **PR3** (the null of Q6: |median Delta_c| < 0.3 for every cell and family) fails: it holds in 12 of the 32 (cell, family) pairs [K:pr3]. Pooled over the 80 objectives, the median Delta is +0.49 (product-lengthscale), +0.51 (additive-lengthscale), +0.50 (product-amplitude) and +0.36 (additive-amplitude) decades, i.e. R2-D2 multiplies the final regret by 3.1, 3.2, 3.2 and 2.3 [K:delta_pooled]. The (family, seed)-cluster bootstrap 95 % interval of the mean Delta excludes zero for the first three cells (0.55 to 1.07, 0.47 to 0.93, 0.63 to 1.33) and not for additive-amplitude (-0.05 to 0.72); the Wilcoxon test over each cell's 80 pairs gives p = 1.0e-7, 4.8e-10, 4.7e-8 and 1.5e-5 [K:delta_pooled, K:delta_wilcoxon].
**PR1** (where S or P is significant under half-Cauchy, the R2-D2 effect has the same sign) holds in 5 of the 7 tested (family, effect) pairs. It fails for the structure effect on decoupled (half-Cauchy -0.25, R2-D2 +0.04) and at gamma = 0.25 (+0.77 against -0.40), because R2-D2 hurts the product cells there far more than the additive ones [K:pr1].
**PR2** (|dS| and |dP| below 0.3) is inconclusive for both: dS has mean -0.36 (90 % bootstrap -0.67 to -0.08) and dP mean -0.08 (-0.31 to +0.14). Per family, the prior family changes the structure effect at gamma = 0.25 and 0.5 (dS -1.16 and -0.97) [K:pr2].
**PR4** (AP within 0.05 of the twin's) reads "differs" for the lengthscale cells, with median paired differences of -0.15 (product-lengthscale, native score) and -0.17 (additive-lengthscale), and -0.22 and -0.19 by sobol_hat; it reads "inconclusive" for the amplitude cells (-0.07 and -0.03 native, -0.07 and -0.06 sobol_hat) [K:pr4].

*[observation]* **The pilot understated the effect.** Gate G3 (aligned10 and decoupled, seeds 0 to 4) fired on additive-amplitude alone (median Delta +0.41), with the other three cells at +0.01 to +0.14 [K:g3]. The full replicate shows why. aligned10 and decoupled are two of the families where the deficit is smallest; the full-replicate medians there are 0.03 to 0.40 and 0.02 to 1.02 [K:delta_family]. A pilot on those two families could not have seen the size of the effect on aligned3 or the interaction sweep.

### 3b. Where and when the R2-D2 deficit appears

![Twin differences by family](figures/twin_delta_by_family.png)

**Figure 5.** Delta = y(R2-D2) - y(half-Cauchy twin) at t = 199 per seed (open markers) and median (bar), for each cell by family; positive means R2-D2 is worse. Grey line: +0.3.

*Interpretation.* The open markers sit mostly above zero in every panel, so the deficit is not one cell's or one family's. Its size follows the families: largest on aligned3 and at gamma = 0 and 0.25, at most 0.40 in median on aligned10, anti_aligned and decoupled (except additive-amplitude's 1.02 on decoupled), and at gamma >= 0.5 large for the product cells but 0.25 or less for the additive ones. Those are the objectives where the half-Cauchy additive cells had already lost to misspecification, so R2-D2 had little left to take.

*[observation]* By family, Delta is largest on aligned3 (0.84 to 1.22), at gamma = 0 (0.57 to 1.22) and, for the product cells, at gamma = 0.25 (2.35 and 1.83); at gamma = 0.5 and 0.75 the additive R2-D2 cells are about as good as their twins (0.11 and 0.25; 0.0015 and 0.02) while the product cells lose 0.54 to 1.46 [K:delta_family].
*[observation]* By the twin's own level: in the third of objectives where the half-Cauchy twin reached the lowest final regret, the median Delta is 1.09 (additive-amplitude), 1.51 (additive-lengthscale), 2.10 (product-amplitude) and 1.96 (product-lengthscale); in the third where it reached the highest, 0.00 to 0.07 [K:delta_level]. A per-objective correlation of y_HC with Delta is biased negative by construction, because noise in y_HC enters Delta with the opposite sign. Over the eight family medians, where that bias is small, the Spearman correlation is still -0.71 to -0.93 [K:delta_level].

![When the deficit opens](figures/twin_delta_over_t.png)

**Figure 6.** The median Delta over the 80 objectives against iteration t, per R2-D2 cell, with the 90 % bootstrap band of the median; grey line: +0.3.

*Interpretation.* All four curves start at zero and stay within 0.07 of it until t = 50: early on, R2-D2 searches as well as half-Cauchy. The deficit then grows steadily, passes the smallest effect of interest between t = 100 and t = 175, and is still growing at t = 199 for three of the four cells. A longer budget would probably widen the gap, not close it.

*[observation]* The median Delta is between 0.00 and 0.07 at t = 50 in all four cells and reaches 0.36 to 0.51 at t = 199; it first reaches 0.3 at t = 100 (additive-lengthscale), 150 (product-lengthscale and product-amplitude) and 175 (additive-amplitude) [K:delta_t].
*[inference; confidence medium-high]* R2-D2 does not slow the coarse search. It limits refinement: R2-D2 cells reach the neighbourhood of the optimum about as fast as their twins and then fail to close in. That is why the deficit is largest exactly where the half-Cauchy cells reach their lowest regrets, and absent where they did not get close either.

### 3c. What the R2-D2 prior does to the posterior

![Posterior allocation](figures/r2d2_posterior_allocation.png)

**Figure 7.** Left: the posterior allocation on the true active set, f_S = (sum over S of the native parameter) / (sum over all 100), per fit at t = 199 (median over the 16 retained draws), half-Cauchy (filled) and R2-D2 (open), 80 fits per cell; the grey band is the R2-D2 prior's own 5 to 95 % interval for |S| = 3 to 10 coordinates. Right: coordinates above the native active cutoff per draw (median over draws, log scale); grey band: the true |S|.

*Interpretation.* Left: under half-Cauchy almost all the posterior relevance sits on the true coordinates. The few additive-lengthscale fits near zero are the all-active readouts of section 6a, in which every coordinate gets the same rho. Under R2-D2 the allocation sits between 0.04 and 0.74, with medians 0.28 to 0.45, mostly above its prior band but far short of 1. The posterior moved a long way from the prior and stopped well short of the half-Cauchy cells. Right: the two parameterizations pay for that leftover relevance differently. The R2-D2 amplitude cells call fewer coordinates active than there are, because their total signal shrank, while the R2-D2 additive-lengthscale cell calls dozens active, because the leftover relevance keeps many inactive coordinates above the rho cutoff.

*[observation]* At t = 199 the posterior allocation on the true set is 0.998 (product-lengthscale), 0.999 (additive-lengthscale), 0.993 (product-amplitude) and 0.976 (additive-amplitude) under half-Cauchy, against 0.435, 0.281, 0.452 and 0.410 under R2-D2 (medians over the 80 fits); it is lower under R2-D2 in 100 %, 82.5 %, 100 % and 98.75 % of the objectives [K:fS_twin]. At t = 50 it is 0.31 to 0.50 under half-Cauchy and 0.075 to 0.11 under R2-D2 [K:fS_t50].
*[observation]* The R2-D2 prior's allocation on a fixed set of |S| coordinates is the sum of |S| Dirichlet(k) shares, a Beta(|S| k, (100 - |S|) k) variable: for |S| = 5 its mean is 0.05 and its 95th percentile 0.11; for |S| = 3 to 10 the means run from 0.03 to 0.10 and the 95th percentiles from 0.077 to 0.18 [K:prior_alloc].
*[observation]* In the amplitude cells the leftover relevance comes with less total signal: sum_i a_sq_i is 0.85 (additive-amplitude) and 0.31 (product-amplitude) under half-Cauchy, 0.22 and 0.17 under R2-D2, and the R2 site's posterior median is 0.18 and 0.15 against the prior mean a / (a + b) = 0.66 [K:stot, K:r2_prior]. Fewer coordinates clear the share cutoff, 2 and 1.25 per draw against 5 and 4 under half-Cauchy [K:fS_twin], and the thresholded recall falls to 0.33 and 0.27 [K:rescore_amp]. In the lengthscale cells omega is large where the allocation is diffuse: the additive-lengthscale twin has R2 0.78 (omega 3.5) and an outputscale of 0.094 against 0.40 under half-Cauchy, with 31.75 coordinates above the rho cutoff per draw against 5; product-lengthscale has R2 0.38 and 6 coordinates per draw against 4 [K:ls_r2].

*[hypothesis; confidence medium-high]* **Mechanism.** The Dirichlet allocation with k = 0.4994 per coordinate resists concentration. A posterior that puts 98 % of the relevance on five of 100 coordinates sits deep in the prior's tail, since a Beta(2.5, 47.4) variable is above 0.11 with probability 5 %. The half-Cauchy cells' independent, heavy-tailed local scales make that concentration cheap. G0 calibrated the marginal count of coordinates above the cutoff (quartiles 14 / 37 / 61 against 17 / 37 / 64), not the joint concentration of relevance, and the two priors differ sharply in the latter [K:prereg, K:prior_alloc]. With the relevance spread, each parameterization degrades in its own way. In the amplitude cells, relevance on 95 inactive coordinates would add variance the data do not show, so the posterior shrinks omega instead, the signal is under-fitted and the true components drop below the cutoff. In the lengthscale cells the leftover allocation keeps many inactive coordinates rough enough to count as active, and the outputscale shrinks to keep their contribution small. Either way the surrogate keeps posterior uncertainty spread over dozens of irrelevant dimensions, which fits the late, refinement-stage deficit of section 3b. The cheapest test is offline: refit stored designs (`experiments/replay.py`) under R2-D2 at a smaller concentration and see whether f_S and AP move towards the half-Cauchy values (section 8, item 3).

### 3d. Convergence under R2-D2

*[observation]* The R2-D2 lengthscale cells mix: gate exclusion 0.7 % (product-lengthscale) and 5.6 % (additive-lengthscale) of iterations against 51 % and 60 % for their twins; median smallest ESS 95 and 87 against 24 and 18; median largest R-hat 1.03 against 1.09 and 1.12 [K:diag]. Their NUTS trees hit the depth-6 cap in 14 % and 16 % of fits, against 95 % and 97 % [K:treecap]. The R2-D2 amplitude cells do not: 100 % of iterations excluded, R-hat 1.51 and 1.53, smallest ESS 6.0 and 5.7, every fit at the tree cap [K:diag, K:treecap], as G2's offline replay found [K:g2].
*[inference]* So the R2-D2 lengthscale cells deliver the converged posteriors the half-Cauchy cells rarely did, and they identify worse. At t >= 100, gate-passing readouts have mean AP 0.65 (product-lengthscale) and 0.57 (additive-lengthscale) under R2-D2, against 0.94 and 0.90 for the half-Cauchy cells' passing readouts [K:id_gate]. The identification deficit is not a convergence artifact; it is what the prior asks for. For the amplitude cells, the depth-6 sampler budget, not the prior family, is the binding constraint.

---

## 4. Identification

### 4a. Ranking across eight families, and what the additive cells invent

![Identification by prior family](figures/identification_by_prior.png)

**Figure 8.** Average precision of the true active set at t = 199 when the 100 coordinates are ranked by the cell's native score (left) or by sobol_hat (right), per run (80 per cell; filled = half-Cauchy, open = R2-D2), with the median (bar).

*Interpretation.* Under half-Cauchy the typical run ranks the true coordinates first (medians 1.0 in all four cells, with either score); the misses are a minority of runs, concentrated in the additive cells on the interaction families and in additive-lengthscale's all-active readouts. Under R2-D2 the whole distribution drops, least in the amplitude cells and most in the lengthscale cells, whose spread reaches below AP 0.3. sobol_hat does not rescue the R2-D2 lengthscale cells, so their ranking problem is in the posterior mean itself, not in how the native score is read.

*[observation]* Pooled over families, AP by native score is 0.955 (product-lengthscale), 0.871 (additive-lengthscale), 0.972 (product-amplitude) and 0.911 (additive-amplitude), median 1.0 in each; by sobol_hat 0.934, 0.943, 0.978, 0.941 [K:id_cell]. Under R2-D2 the native AP is 0.769, 0.688, 0.900 and 0.832 (medians 0.81, 0.73, 0.91, 0.89) [K:id_cell].
*[observation]* The additive cells lose ranking quality with interactions: additive-lengthscale's AP is 0.811, 0.744 and 0.701 at gamma = 0.25, 0.5, 0.75, additive-amplitude's 0.892, 0.793, 0.753, while the product cells stay at 1.0 except product-amplitude at gamma = 0.75 (0.963) [K:id_family]. The cause is the first narrative's false positive, now more frequent: 5, 8 and 8 additive-amplitude runs and 6, 7 and 6 additive-lengthscale runs at gamma = 0.25, 0.5, 0.75 declare an inactive coordinate active, against none for product-lengthscale and one product-amplitude run [K:fp]. In additive-lengthscale the false coordinate is nearly white noise: the largest off-S rho has median 5.8, 41,851 and 2,015 at the three gamma values, i.e. a lengthscale of 0.005 to 0.4 [K:fp].

### 4b. The threshold's units, and re-scored active sets

*[observation]* The share threshold is applied to the design-standardized target, whose variance BO inflates. At t = 199 the mean y_std^2 of the half-Cauchy cells' runs is 2.40 (aligned10), 1.91 (decoupled), 1.48 (anti_aligned), 1.58, 2.09, 2.64 and 3.67 (gamma = 0, 0.25, 0.5, 0.75) and 1.04 (aligned3) [K:ystd]. In the model's units anti_aligned's smallest share, 0.03, therefore becomes 0.020, the cutoff itself, decoupled's 0.04 becomes 0.021 and aligned10's 0.10 becomes 0.042 [K:ystd].
*[observation]* Re-scored from the stored draws at t = 199, without refitting, by multiplying each draw's shares by y_std^2 before the 0.02 cutoff, the amplitude cells' mean recall rises from 0.789 to 0.872 (additive-amplitude) and from 0.707 to 0.813 (product-amplitude) at unchanged precision (0.94 and 0.995), and F1 from 0.840 to 0.894 and from 0.795 to 0.882 [K:rescore_amp]. That is 36 to 39 % of the missing recall [K:rescore_frac]. The parameterization-neutral rule sobol_hat > 0.02 does better still: F1 0.916 (additive-amplitude), 0.920 (product-amplitude), 0.898 (additive-lengthscale) and 0.861 (product-lengthscale) [K:rescore_sobol].
*[observation]* The additive-lengthscale cell's rule thresholds rho_i alone, but a component's variance there is outputscale x v(ell_i). Thresholding that variance share (outputscale x v(ell_i) / (1 - noise) > 0.02) gives half-Cauchy additive-lengthscale precision 0.933 and recall 0.775 with 4.65 coordinates called active per run, against 7.78 under the rho rule [K:rescore_al]. For the R2-D2 twin it removes the inflated count: 0.63 coordinates per run instead of 30.9, at recall 0.137 [K:rescore_al]. The R2-D2 additive-lengthscale posterior spreads a small total variance over many coordinates, and almost none of them carries 2 % of it.
*[inference]* The first narrative's diagnosis (section 3 there) holds and can now be sized: about two fifths of the amplitude cells' missing recall is the units, the rest is shrinkage and the unconverged chain. A paper should report sobol_hat > 0.02, or the native rule re-scored in the labels' units, not p_active as recorded.

### 4c. Share against slope on anti_aligned and decoupled (SQ1, P1b)

![Share against slope on anti_aligned](figures/share_vs_slope_anti_aligned.png)

**Figure 9.** anti_aligned: for each of the six active coordinates (x: rank by variance share, from share 0.35 at lengthscale 3.0 to share 0.03 at lengthscale 0.06), its median position among the six when ranked by the cell's native score (coloured, filled: half-Cauchy; open dashed: R2-D2) or by sobol_hat (dark grey, crosses). The solid grey diagonal is an ordering by share; the dotted grey one an ordering by slope (roughness).

*Interpretation.* sobol_hat follows the share diagonal in all four panels: the parameterization-neutral readout recovers variance shares whatever the cell. The amplitude cells' native scores follow the share diagonal too, with some scatter. The additive-lengthscale native score runs along the slope diagonal for ranks 1 to 5, putting the roughest of them first; product-lengthscale's is nearly flat over ranks 1 to 5, though its per-run correlation favours the slope ordering (0.65 against -0.10). Every cell's native score misses rank 6 (share 0.03), which sits at the deflated cutoff. The R2-D2 twins' lines are flatter, i.e. less ordered by either label.

*[observation]* The realized slope shares on anti_aligned are 0.089, 0.109, 0.145, 0.161, 0.226 and 0.270 for the shares 0.35 down to 0.03 [K:labels_anti]. Over all six active coordinates, the median per-run Spearman correlation of the native score with the share is 0.74 (additive-amplitude), 0.80 (product-amplitude), -0.06 (additive-lengthscale) and 0.34 (product-lengthscale); with the slope share it is -0.26, -0.51, 0.09 and -0.06; sobol_hat's correlation with the share is 0.94 in three cells and 0.83 in product-lengthscale [K:p1b_all6]. The smallest-share coordinate is detected in at most 3 of 10 runs by any half-Cauchy cell [K:p1b_detect]. Without it (ranks 1 to 5), additive-lengthscale's native score correlates 0.90 with the slope share and -0.75 with the share, slope ahead in 10 of 10 runs, and product-lengthscale's 0.65 and -0.10, slope ahead in 7 of 10; the amplitude cells' scores correlate 0.60 and 0.65 with the share [K:p1b_r15]. On decoupled the native score correlates with the share at 0.66 (additive-amplitude) and 0.87 (product-amplitude); additive-lengthscale correlates more with the slope share than with the share (0.77 against 0.66), product-lengthscale less (0.54 against 0.66) [K:p1b_dec].
*[inference]* **The brief's P1b**, half by half. The lengthscale half (the lengthscale column tracks slope better than share) is supported in direction for additive-lengthscale on both families and for product-lengthscale on anti_aligned's five detectable coordinates. The amplitude half (Spearman > 0.8 with the share) is not supported as stated: 0.74 and 0.80 on anti_aligned, 0.66 and 0.87 on decoupled. This is the first narrative's decoupled finding (lengthscale scores order by roughness, amplitude scores by importance with roughness leaking in), confirmed on the family built to test it.

### 4d. Lock-on

*[observation]* On anti_aligned the half-Cauchy cells reach a median AP of 0.9 at t = 100 (additive-amplitude), 150 (product-amplitude) and 175 (additive-lengthscale), and product-lengthscale never does (0.86 at t = 199); of the R2-D2 cells only additive-amplitude does, at t = 175 [K:lockon]. 200 evaluations do not saturate identification on that family.

---

## 5. Diagnostics and what they license

![NUTS diagnostics](figures/diagnostics.png)

**Figure 10.** Over all iterations of all runs: the largest split-R-hat per fit (left), the smallest effective sample size per fit (middle; log scale) and the gate-exclusion rate against t in bins of 20 (right); solid lines half-Cauchy, dashed R2-D2. From the stage-4 analysis (rerun on Triton).

*Interpretation.* The cells fall into three groups. The amplitude cells of both prior families form one mass at R-hat about 1.5 and ESS about 6 and are excluded at every t, so R2-D2 did nothing for their sampler. The half-Cauchy lengthscale cells straddle the gate, worst around t = 60 to 80. The R2-D2 lengthscale cells sit at R-hat near 1 and ESS near 100 throughout. Convergence and identification therefore point in opposite directions across the prior families, and a paper cannot use "passes the gate" as a proxy for "reads the active set well".

*[observation]* The half-Cauchy amplitude cells are excluded at every iteration on every family (R-hat 1.49 and 1.51, smallest ESS 6.1 and 5.9), and the half-Cauchy lengthscale cells at 51 % and 60 % of iterations [K:diag]; the latter's exclusion rate peaks at 0.73 and 0.75 around t = 60 and falls to 0.26 and 0.49 by t = 180 [K:gate_t]. What survives for the amplitude cells is what survived before: regret, which is what the loop actually did, and the ranking, AP 0.97 and 0.91 [K:id_cell]; p_active as a calibrated probability does not.

---

## 6. Things that look wrong

### 6a. The all-active readouts

*[observation]* Under half-Cauchy, additive-lengthscale declares 50 or more coordinates active in 229 readouts: 199 on aligned3 (5 runs, the first narrative's mode), 16 on anti_aligned (3 runs), 2 on decoupled and 6 each at gamma = 0.5 and 0.75 [K:degen_hc]; in 226 of them the median off-S rho is 10 or more (off-S lengthscale below 0.32): the rough-everywhere mode [K:kinds]. An anti_aligned example (seed 09, t = 98, a gate-passing fit): outputscale 0.0051, tau^2 172, median lengthscale 0.06 on S and 0.08 off S [K:collapse_ex].
*[observation]* The R2-D2 additive-lengthscale cell declares 50 or more active in 3,967 of its 14,400 readouts (27.5 %), 92 % of them from gate-passing fits [K:degen_r2]; at t >= 100 the rate is 86 % on decoupled, 40 % on aligned10, 37 % on anti_aligned and 21 to 29 % on the interaction families with gamma > 0 [K:degen_rate]. Two kinds: 1,803 readouts whose median off-S rho is below 1 (off-S lengthscales between about 1 and the 2.56 cutoff, outputscale 0.02 to 0.07), components that count as active under the rho rule but carry almost no variance, and 1,065 rough-everywhere readouts, about five times as many as under half-Cauchy [K:kinds, K:collapse_ex]. The R2-D2 product-lengthscale cell shows the mode too: 307 readouts in 13 runs on decoupled and gamma = 0.5 and 0.75 [K:degen_pl].
*[inference; revises the first narrative's 5a]* The first narrative read the mode as a second posterior mode that single chains visit by chance and R-hat cannot see. Under R2-D2 the chains mix (R-hat about 1.03) and still sit in it, so the rough-everywhere configuration is a real region of the additive-lengthscale posterior, made more probable by a prior that does not concentrate relevance. The guard the amplitude cells have against it (the LogNormal on ell) is missing in both lengthscale columns. The variance-share rule of section 4b removes the threshold-hugging kind from the active-set count; the rough-everywhere kind needs sobol_hat or a readout pooled over iterations.

### 6b. oracle_S on eight families, and the headroom gate

*[observation]* oracle_S re-queries its own neighbourhood on every family: 8 to 24 % of its queries at t >= 100 lie within 0.01 of an earlier one in every coordinate (anti_aligned 10 %, gamma = 0, 0.5, 0.75: 16, 15 and 8.5 %), against at most 1.7 % for any cell and none for dsp_map [K:neardup].
*[observation]* **The brief's headroom gate** (oracle_S beats dsp_map by more than two standard errors at D = 100, T = 200) is met at gamma = 0.25, 0.5 and 0.75 (4.3, 2.8 and 3.9 standard errors of the mean paired difference in y) and on none of the five families without interactions (-1.6 to +0.56) [K:headroom].
*[inference]* On those five the half-Cauchy cells beat dsp_map by half a decade and more (section 2), so the headroom exists; oracle_S, a MAP ARD model of the true coordinates, cannot exploit additivity and does not measure it. The first narrative's proposal stands: the gate needs a structure-matched oracle.
*[observation]* The vertex trap is shared. On aligned3 seed 08, product-lengthscale, its R2-D2 twin, additive-lengthscale-R2, additive-amplitude-R2 and oracle_S all end at regret 0.018984 on one vertex of the active subspace (identical in S, different off S); at gamma = 0 seed 08, six methods end at 0.025848 the same way [K:vertex].

### 6c. Other things

1. **dsp_map's fit is fragile at this dimension**: 65 iterations fell back to a random point after NotPSDError, none before t = 83, and 225 survived only through the Adam fallback [K:dsp].
2. **Heavy tails at gamma >= 0.5.** At gamma = 0.75, 4 additive-amplitude, 2 additive-lengthscale, 5 additive-lengthscale-R2, 3 additive-amplitude-R2, 3 product-amplitude-R2 and 5 product-lengthscale-R2 runs end with regret above 1, against none for product-amplitude and oracle_S [K:lost].
3. **Cost is not comparable across prior families as recorded.** The half-Cauchy cells' fit-plus-acquisition time sums to 4,013 GPU-hours, 87 % of additive-amplitude's in the acquisition [K:cost_hc]; the R2-D2 cells' sums to 4,192 hours, but 302 of the 320 R2-D2 runs shared an H200 with up to seven others under MPS, so those are wall-hours, not GPU-hours [K:cost_r2]. The like-for-like comparison is G2's: an R2-D2 fit costs 1.02 to 1.09 times its twin's on the same device [K:g2cost].

---

## 7. Consequences for the paper

Rule (section 2): **SUPPORTED** = paired, at least 9/10 seeds, Wilcoxon p <= 0.01; **SUGGESTIVE** = the median favours the claim and (p <= 0.05 or at least 8/10 seeds) but not SUPPORTED; **NOT SUPPORTED** otherwise. For pooled effects over the 80 objectives the rule is the preregistered cluster bootstrap: **SUPPORTED** = the 95 % interval of the mean excludes zero; descriptive claims are labelled. Deciding cells are rows of the snapshot's tables unless a `tables/` file of this narrative is named.

| # | Claim | Verdict | Deciding cell |
|---|---|---|---|
| 1 | Every half-Cauchy cell beats sobol on every family | SUPPORTED in 30 of 32 (family, cell); SUGGESTIVE at gamma = 0.75 for PL and AL | paired_wilcoxon reference = sobol: 26 rows 10/10; PL 9/10, p = 0.0195 and AL 9/10, p = 0.0137 at gamma = 0.75 |
| 2 | Every R2-D2 cell beats sobol on every family | NOT SUPPORTED | AL-R2 7/10, p = 0.275 and AA-R2 7/10, p = 0.105 at gamma = 0.75; PL-R2 8/10, p = 0.084 at gamma = 0.25 |
| 3 | AA beats dsp_map and oracle_S on anti_aligned | SUPPORTED | 10/10, p = 0.00195 in both rows |
| 4 | PA beats dsp_map and oracle_S on anti_aligned | SUPPORTED | 9/10, p = 0.00586 in both rows |
| 5 | PL is the worst cell on anti_aligned | SUPPORTED | cell-vs-cell: 1/10, 0/10, 1/10 against AL, PA, AA; p <= 0.0039 |
| 6 | The additive cells beat PA at gamma = 0 | NOT SUPPORTED | AL vs PA 5/10, p = 0.92; AA vs PA 4/10, p = 0.63 |
| 7 | AL, PA and AA beat oracle_S at gamma = 0 | SUPPORTED | 10/10, p = 0.00195 in each row |
| 8 | The product cells beat the additive cells at gamma = 0.5 | SUGGESTIVE at best | PL vs AA 8/10, p = 0.037; PL vs AL 5/10; PA vs AA and PA vs AL 7/10, p = 0.13 |
| 9 | PA beats every other cell at gamma = 0.75 | SUGGESTIVE | 9/10, p = 0.049 (PL); 9/10, p = 0.0098 (AL); 8/10, p = 0.027 (AA) |
| 10 | gamma* lies in (0.1, 0.5) and is the same for both parameterizations (P3) | NOT SUPPORTED | tables/interaction_sweep_gamma_star.csv: AL - PL 0.072 [0.030, 0.143]; AA - PA no crossing |
| 11 | Amplitude beats lengthscale within the product structure (PA - PL) | SUPPORTED (pooled) | tables/within_structure_contrasts_pooled.csv: mean -0.70, 95 % [-1.03, -0.39]; p <= 0.05 on 5 of 8 families |
| 12 | Amplitude and lengthscale differ within the additive structure (AA - AL) | NOT SUPPORTED (pooled); decoupled only | 95 % [-0.30, +0.11]; decoupled 9/10, p = 0.0039 |
| 13 | The preregistered parameterization main effect P_HC is nonzero | SUPPORTED (pooled) | effects_pooled: P_HC mean -0.397, 95 % [-0.585, -0.214] |
| 14 | P2: structure exceeds parameterization on aligned objectives | SUPPORTED on aligned10; NOT SUPPORTED on aligned3 | effects_by_family: aligned10 S -0.43 (Holm 0.0195) vs P -0.19 (Holm 0.037); aligned3 neither significant |
| 15 | P2: a parameterization effect appears, if at all, on decoupled | NOT SUPPORTED | effects_by_family: P_HC negative on 8/8, Holm < 0.05 on aligned10, anti_aligned, decoupled |
| 16 | PR3: R2-D2 changes final regret by less than 0.3 everywhere | NOT SUPPORTED | pr3_twin_medians: holds in 12 of 32 |
| 17 | R2-D2 worsens final regret in each cell | SUPPORTED for PL, AL, PA; SUGGESTIVE for AA | effects_pooled: 95 % of mean Delta [0.55, 1.07], [0.47, 0.93], [0.63, 1.33]; AA [-0.05, 0.72] with Wilcoxon p = 1.5e-5 |
| 18 | PR1: significant half-Cauchy effects keep their sign under R2-D2 | NOT SUPPORTED in 2 of 7 | pr1_sign_agreement: decoupled S, interaction_g0.25 S |
| 19 | PR2: the prior family leaves S and P unchanged (equivalence) | NOT SUPPORTED (inconclusive) | effects_pooled: dS 90 % [-0.67, -0.08]; dP [-0.31, +0.14] |
| 20 | PR4: AP within 0.05 of the twin's | NOT SUPPORTED | pr4: lengthscale cells "differs", amplitude cells "inconclusive" |
| 21 | The R2-D2 lengthscale cells converge | SUPPORTED (descriptive) | diagnostics_by_method: exclusion 0.0067 and 0.056 |
| 22 | R2-D2 fixes the amplitude cells' sampler | NOT SUPPORTED | diagnostics_by_method: exclusion 1.0, R-hat 1.51 and 1.53, tree cap 100 % |
| 23 | All half-Cauchy cells rank the active set well on all eight families | SUPPORTED (descriptive) | identification_by_cell: AP 0.87 to 0.97, median 1.0 |
| 24 | sobol_hat recovers variance shares on anti_aligned, whatever the cell | SUPPORTED (descriptive) | tables/share_vs_slope_spearman_summary.csv: 0.83 to 0.94 |
| 25 | P1b, amplitude half: native score tracks the share with Spearman > 0.8 | NOT SUPPORTED | 0.74 / 0.80 (anti_aligned), 0.66 / 0.87 (decoupled) |
| 26 | P1b, lengthscale half: native score tracks the slope share better than the share | SUGGESTIVE | AL 10/10 runs on anti_aligned ranks 1 to 5, 0.77 vs 0.66 on decoupled; PL 7/10, and not on decoupled |
| 27 | p_active > 0.5 is a calibrated active-set rule in the amplitude cells | NOT SUPPORTED | 100 % gate failure; re-scoring in the labels' units recovers 36 to 39 % of the missing recall |
| 28 | The all-active readouts are an artifact of unmixed chains | NOT SUPPORTED | tables/degenerate_scan_summary.csv: 92 % of AL-R2's from gate-passing fits |
| 29 | The oracle-vs-DSP headroom gate is met | Only at gamma >= 0.25 | tables/headroom_vs_dsp_map.csv: 4.3, 2.8, 3.9 SE; -1.6 to +0.56 elsewhere |
| 30 | PA is the best method pooled over the study | SUPPORTED (descriptive) | tables/pooled_final_regret_by_method.csv: median y -1.92, mean rank 3.09; top two of the cells on 7 of 8 families |

---

## 8. What to run next, ordered by information per GPU-hour

1. **Re-score, no GPU.** Report sobol_hat > 0.02 and the native rule re-scored in the labels' units (section 4b) beside p_active; add a readout pooled over the last k iterations, which smooths over the all-active readouts of section 6a. The re-scoring code is `compute3.py` here; the pooled readout needs only coords.csv.
2. **The amplitude cells' sampler, offline.** G2 showed that both prior families' amplitude cells sit at the depth-6 tree cap [K:g2]. `experiments/replay.py` refits stored designs with a `--max-tree-depth` override, so depth 8 and 10 and four chains on aligned10 and decoupled at t = 100 and 199 decide whether those cells' readouts can be trusted at all. The G2 replay (960 R2-D2 fits and 240 control refits) was budgeted at 40 to 60 GPU-hours at depth 6 [K:g2budget]; depth 8 and 10 allow 4 and 16 times as many leapfrog steps per fit.
3. **The R2-D2 concentration hypothesis, offline.** Replay the R2-D2 cells at a smaller Dirichlet concentration k on the same stored designs and read f_S, the active count and AP (section 3c). If f_S rises towards the half-Cauchy values and AP with it, the in-loop deficit of section 3b has its explanation, at the cost of one G2-sized replay.
4. **A structure-matched oracle; CPU.** An additive GP on S for the additive families and a product one for the interaction families, or the cells themselves restricted to S. Replaces the reference rows of section 6b and gives the headroom gate a meaning on the families without interactions.
5. **gamma = 0.10.** `interaction_g0.10` is defined and unrun; gamma* in the lengthscale column sits between 0 and 0.25 (section 2c). The two lengthscale cells at 10 seeds cost about (2.3 + 12.5) x 10 = 148 GPU-hours at the half-Cauchy runs' median run times [K:cost_runs]; adding the amplitude cells brings it to about 460.
6. **Families not yet run**: rotated_t0/t15/t45 (axis alignment failing), dense_weak (sparsity failing) and aligned10_sin, and the brief's embedded Hartmann-6 for SQ2's comparability.
7. **The cost lever is the acquisition**: 87 % of additive-amplitude's time [K:cost_hc]. Vectorising the centered kernels' per-coordinate loop would cut everything above *[hypothesis, from the first narrative's GPU notes; unmeasured]*.

---

## 9. Claims ledger

`claims_ledger.csv` lists every [L#] tag above with the file, row and column (or figure) that decides it, and whether the entry is an observation, an inference or a hypothesis. `snap/` is the stage-4 snapshot `saasbo/sagp_analysis/r2d2/2026-10-02-1420/`; `tables/` and `figures/` are this narrative's own; `prev/` is the first narrative's directory. Arithmetic on cited numbers is marked "derived" with the operands named.

Where the snapshot and these tables disagree: nowhere; the per-run AP, active counts and final log regret match to 1e-15 [K:selfcheck]. Where this narrative revises the first: the parameterization effect (claim 21 there), the all-active mode's nature (5a there) and its reach, and "every cell beats sobol in every family".

---

## 10. Summary (150 words, results-and-discussion register)

On eight synthetic 100-dimensional objectives, a 2x2 of fully Bayesian sparse GP surrogates (additive or product structure; sparsity on lengthscales or amplitudes) was run under two sparsity-prior families, half-Cauchy and R2-D2, against quasi-random search, a dimension-scaled MAP GP and an oracle on the true coordinates, with 200 evaluations and 10 paired seeds. Under half-Cauchy, amplitude sparsity beat SAASBO's lengthscale sparsity within the product kernel on most objectives, and product-amplitude was the best method overall. The additive kernel's advantage ended by an interaction share of about 0.07 among lengthscale cells and never existed among amplitude cells, earlier than predicted. R2-D2, calibrated to the same prior active count, raised final regret in every cell by a factor of two to three. The deficit appeared late in the run, where the half-Cauchy cells refined their optimum, and with posteriors that left most relevance on inactive coordinates. Ranking of active coordinates was robust; thresholded active sets need re-scoring in the labels' units.
