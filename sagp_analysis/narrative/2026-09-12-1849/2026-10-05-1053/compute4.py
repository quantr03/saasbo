#!/usr/bin/env python
"""Small summaries over the per-run table (compute.py) and the snapshot's final-regret table, read-only.

1. Every method pooled over the 80 (family, seed) units: median and quartiles of y = log10(max(r_199, 1e-8)),
   the mean within-seed rank among the 11 methods, and per family the rank of each half-Cauchy cell among
   the four half-Cauchy cells (by the family's median y).
2. Runs that end with regret above 1 (about one unit-variance standard deviation of f under nu) per method and
   family.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(sys.argv[1])
TAB = OUT / "tables"
SNAP = Path("/scratch/work/tranq8/saasbo/sagp_analysis/r2d2/2026-10-02-1420/tables")
HC = ["product-lengthscale", "additive-lengthscale", "product-amplitude", "additive-amplitude"]

runs = pd.read_csv(TAB / "per_run_last_readout.csv", dtype={"seed": str})
runs["rank_in_seed"] = runs.groupby(["family", "seed"]).y_199.rank(method="average")
pooled = runs.groupby("method").agg(n=("y_199", "size"), median_y=("y_199", "median"),
                                    q1_y=("y_199", lambda x: float(np.quantile(x, 0.25))),
                                    q3_y=("y_199", lambda x: float(np.quantile(x, 0.75))),
                                    mean_rank_within_seed=("rank_in_seed", "mean"),
                                    runs_regret_gt_1=("regret_199", lambda x: int((x > 1).sum()))).reset_index()
pooled = pooled.sort_values("median_y")
pooled.to_csv(TAB / "pooled_final_regret_by_method.csv", index=False)
print(pooled.round(3).to_string(index=False))

fr = pd.read_csv(SNAP / "final_regret_t199.csv")
h = fr[fr.method.isin(HC)].copy()
h["rank_among_hc"] = h.groupby("family").median_y.rank(method="min").astype(int)
pv = h.pivot(index="family", columns="method", values="rank_among_hc")[HC]
pv.to_csv(TAB / "hc_cell_rank_by_family.csv")
print("\nrank of each half-Cauchy cell among the four, by the family's median y:\n", pv.to_string())
print("\nfamilies in the top two:", {c: int((pv[c] <= 2).sum()) for c in HC})

lost = runs[runs.regret_199 > 1].groupby(["family", "method"]).size().unstack(fill_value=0)
lost.to_csv(TAB / "runs_regret_gt_1.csv")
print("\nruns with final regret > 1:\n", lost.to_string())
print("\nDONE4")
