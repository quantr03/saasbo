# sagp study: narrative analysis, 2026-10-05-1053 (both prior families, 880 runs)

Interpretive account of all 880 runs (8 families x 11 methods x 10 seeds: 4 half-Cauchy cells, their 4 R2-D2
twins, sobol, dsp_map, oracle_S), built on the stage-4 snapshot `saasbo/sagp_analysis/r2d2/2026-10-02-1420`
(read-only). Supersedes `../2026-09-12-1849` (280 runs). Published page: see `artifact/ARTIFACT_URL.txt`.

- `NARRATIVE.md`        the narrative (generated from `NARRATIVE_src.md` + `ledger_src.csv`: tags numbered by first use).
- `claims_ledger.csv`   89 rows, one per [L#] tag: claim, values, source file, locator, kind.
- `figures/`            10 PNGs; regret_curves, final_regret_strip, diagnostics from `rerun-stage4/`, the rest from `figures.py`.
- `tables/`             this narrative's own computations (compute_labels.py, compute.py, compute_draws.py,
                        compute3.py, compute4.py; Slurm logs in `logs/`, analysis venv `sagp_analysis/2026-09-12-1428/venv`).
- `rerun-stage4/`       the snapshot's analyze.py rerun on Triton with its pinned versions (numpy 1.26.4, scipy 1.16.3,
                        pandas 2.3.3, matplotlib 3.10.6); `tables_vs_committed_snapshot.csv`: 22/34 identical, 11 within
                        8e-16 relative, inventory differs only in csv_mtime.
- `artifact/`           build_page.py (page from NARRATIVE.md + ledger), head_style.html (the first page's styles).

Gotchas: run every sbatch with OMP/OPENBLAS/MKL_NUM_THREADS = SLURM_CPUS_PER_TASK and >= 2 CPUs (a 1-CPU job stalled in
BLAS); 302 of the 320 R2-D2 runs ran packed up to 8 per H200, so their summed hours are wall-hours, not GPU-hours;
realized slope shares (labels.g) differ from the thesis's tab_anti_aligned.tex in the third decimal across machines
(f* agrees with the manifests to 9e-6 here).
