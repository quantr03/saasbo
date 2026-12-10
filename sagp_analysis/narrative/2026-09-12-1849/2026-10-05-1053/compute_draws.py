#!/usr/bin/env python
"""Posterior structure from the retained NUTS draws (samples/tNNN.npz), half-Cauchy cells against their
R2-D2 twins, on all 8 families x 10 seeds at t in {50, 100, 199}; plus the draws of every all-active
readout of the two additive-lengthscale cells. Read-only on runs/ and runs_r2d2/; needs tables/ from
compute.py (readouts_all_t.csv.gz, degenerate_scan_flagged.csv) and compute_eps.py.

Per fit, each quantity is the median over the 16 retained draws:
- amplitude cells: S_tot = sum_i a_sq_i; f_S = sum_{i in S} a_sq_i / S_tot (the posterior allocation on the
  true set); n_active = #{i : a_sq_i / (1 - noise) > ACTIVE_EPS} (readouts.shares_from_amplitudes, the rule
  p_active uses); the largest off-S a_sq; the median a_sq on S.
- lengthscale cells: f_S = sum_{i in S} rho_i / sum_i rho_i (for R2-D2 exactly the Dirichlet allocation
  on S, since rho = R2D2_RHO_SCALE * omega * phi); n_active = #{i : rho_i > RHO_EPS}; median rho on and off
  S; outputscale; noise.
- R2-D2 fits also give R2 (the Beta site) and omega = R2 / (1 - R2); half-Cauchy fits give tau^2.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path("/scratch/work/tranq8/saasbo")
OUT = Path(sys.argv[1])
TAB = OUT / "tables"
EPS = json.load(open(TAB / "eps_constants.json"))
RHO_EPS, ACTIVE_EPS = EPS["RHO_EPS"], EPS["ACTIVE_EPS"]
FAMILIES = ["aligned3", "aligned10", "anti_aligned", "decoupled",
            "interaction_g0.00", "interaction_g0.25", "interaction_g0.50", "interaction_g0.75"]
HC_CELLS = ["product-lengthscale", "additive-lengthscale", "product-amplitude", "additive-amplitude"]
CELLS = HC_CELLS + [c + "_r2d2" for c in HC_CELLS]
SEEDS = [f"{s:02d}" for s in range(10)]
TS = [50, 100, 199]
R2D2_K = 0.49942145555129697  # sagp.gp.R2D2_K, the per-coordinate Dirichlet concentration


def run_dir(fam, m, s):
    return REPO / ("runs_r2d2" if m.endswith("_r2d2") else "runs") / fam / m / f"seed{s}"


def fit_stats(z, S, amplitude):
    off = np.ones(100, bool)
    off[S] = False
    noise = np.asarray(z["noise"], float).reshape(-1)
    out = dict(status=str(z["status"]), n_draws=int(noise.shape[0]), noise=float(np.median(noise)))
    if amplitude:
        a = np.asarray(z["a_sq"], float)
        tot = a.sum(1)
        share = a / (1.0 - noise[:, None])
        share[noise >= 1.0] = np.nan
        n_act = np.sum(share > ACTIVE_EPS, axis=1)
        out.update(S_tot=float(np.median(tot)), f_S=float(np.median(a[:, S].sum(1) / tot)),
                   n_active_draw=float(np.median(n_act)), n_active_draw_max=int(n_act.max()),
                   native_on_median=float(np.median(a[:, S])), native_off_median=float(np.median(a[:, off])),
                   native_off_max=float(np.median(a[:, off].max(1))), off_sum=float(np.median(a[:, off].sum(1))),
                   ell_on_median=float(np.median(np.asarray(z["kernel_ell"])[:, S])),
                   ell_off_median=float(np.median(np.asarray(z["kernel_ell"])[:, off])))
    else:
        rho = np.asarray(z["kernel_inv_length_sq"], float)
        n_act = np.sum(rho > RHO_EPS, axis=1)
        out.update(f_S=float(np.median(rho[:, S].sum(1) / rho.sum(1))), n_active_draw=float(np.median(n_act)),
                   n_active_draw_max=int(n_act.max()), draws_ge50_active=int((n_act >= 50).sum()),
                   native_on_median=float(np.median(rho[:, S])), native_off_median=float(np.median(rho[:, off])),
                   native_off_max=float(np.median(rho[:, off].max(1))),
                   ell_on_median=float(np.median(rho[:, S] ** -0.5)), ell_off_median=float(np.median(rho[:, off] ** -0.5)),
                   outputscale=float(np.median(z["outputscale"])))
    if "r2d2_R2" in z.files:
        R2 = np.asarray(z["r2d2_R2"], float).reshape(-1)
        out.update(R2=float(np.median(R2)), omega=float(np.median(R2 / (1 - R2))))
    if "kernel_tausq" in z.files:
        out.update(tausq=float(np.median(z["kernel_tausq"])))
    return out


rows = []
for fam in FAMILIES:
    for m in CELLS:
        amp = "amplitude" in m
        for s in SEEDS:
            d = run_dir(fam, m, s)
            S = sorted(int(c) for c in json.loads((d / "manifest.json").read_text())["objective"]["S"])
            for t in TS:
                with np.load(d / "samples" / f"t{t:03d}.npz", allow_pickle=True) as z:
                    rows.append(dict(family=fam, method=m, seed=s, t=t, n_S=len(S),
                                     prior_family="R2D2" if m.endswith("_r2d2") else "HC",
                                     cell=m.replace("_r2d2", ""), **fit_stats(z, S, amp)))
        print(fam, m, flush=True)
per = pd.DataFrame(rows)
per.to_csv(TAB / "draws_structure_per_fit.csv", index=False)

cols = ["f_S", "n_active_draw", "S_tot", "off_sum", "native_on_median", "native_off_median", "native_off_max",
        "ell_on_median", "ell_off_median", "outputscale", "noise", "R2", "omega", "tausq"]
summ = per.groupby(["cell", "prior_family", "family", "t"])[[c for c in cols if c in per]].median().reset_index()
summ.to_csv(TAB / "draws_structure_summary.csv", index=False)
pooled = per.groupby(["cell", "prior_family", "t"])[[c for c in cols if c in per]].median().reset_index()
pooled.to_csv(TAB / "draws_structure_pooled.csv", index=False)
print("\npooled over families (median over the 80 fits at each t):\n",
      pooled[["cell", "prior_family", "t", "f_S", "n_active_draw", "S_tot", "R2", "omega", "outputscale", "noise"]]
      .round(4).to_string(index=False))

# twin differences at t = 199, per (family, seed) unit
w = per[per.t == 199].pivot_table(index=["family", "seed", "cell"], columns="prior_family",
                                   values=["f_S", "n_active_draw", "S_tot", "noise"])
tw = pd.DataFrame({f"{v}_{pf}": w[(v, pf)] for v in ["f_S", "n_active_draw", "S_tot", "noise"] for pf in ("HC", "R2D2")
                   if (v, pf) in w.columns}).reset_index()
tw["f_S_diff"] = tw.f_S_R2D2 - tw.f_S_HC
tw["n_active_diff"] = tw.n_active_draw_R2D2 - tw.n_active_draw_HC
tw.to_csv(TAB / "draws_twin_t199_per_unit.csv", index=False)
twc = tw.groupby("cell").agg(n=("seed", "size"), f_S_HC=("f_S_HC", "median"), f_S_R2D2=("f_S_R2D2", "median"),
                             frac_f_S_lower_R2D2=("f_S_diff", lambda x: float((x < 0).mean())),
                             n_active_HC=("n_active_draw_HC", "median"), n_active_R2D2=("n_active_draw_R2D2", "median"),
                             S_tot_HC=("S_tot_HC", "median"), S_tot_R2D2=("S_tot_R2D2", "median")).reset_index()
twc.to_csv(TAB / "draws_twin_t199_summary.csv", index=False)
print("\ntwins at t = 199 (median over 80 units):\n", twc.round(4).to_string(index=False))

# the R2-D2 prior's own allocation on a fixed set of |S| coordinates: sum of |S| Dirichlet(k) shares ~ Beta(|S| k, (D - |S|) k)
prior = []
for nS in (3, 5, 6, 8, 10):
    b = stats.beta(nS * R2D2_K, (100 - nS) * R2D2_K)
    prior.append(dict(n_S=nS, prior_mean_f_S=float(b.mean()), prior_q05=float(b.ppf(0.05)), prior_median=float(b.median()),
                      prior_q95=float(b.ppf(0.95))))
pd.DataFrame(prior).to_csv(TAB / "r2d2_prior_allocation_on_S.csv", index=False)
print("\nR2-D2 prior allocation on |S| fixed coordinates:\n", pd.DataFrame(prior).round(4).to_string(index=False))

# draws of the all-active readouts (>= 50 declared active) of both additive-lengthscale cells, at the last such t and at
# the latest sparse readout before it (n_pred_active <= |S| + 2), as the first narrative did for aligned3 seeds 02 and 08
ro = pd.read_csv(TAB / "readouts_all_t.csv.gz", dtype={"seed": str})
flag = pd.read_csv(TAB / "degenerate_scan_flagged.csv", dtype={"seed": str})
flag = flag[flag.method.isin(["additive-lengthscale", "additive-lengthscale_r2d2"]) & (flag.n_readouts_ge50_active > 0)]
rows = []
for r in flag.itertuples(index=False):
    d = run_dir(r.family, r.method, r.seed)
    S = sorted(int(c) for c in json.loads((d / "manifest.json").read_text())["objective"]["S"])
    rr = ro[(ro.family == r.family) & (ro.method == r.method) & (ro.seed == r.seed)].sort_values("t")
    t_bad = int(rr[rr.n_pred_active >= 50].t.max())
    sparse = rr[(rr.n_pred_active <= len(S) + 2) & (rr.t < t_bad)]
    picks = [("all-active", t_bad)] + ([("sparse", int(sparse.t.max()))] if len(sparse) else [])
    for mode, t in picks:
        with np.load(d / "samples" / f"t{t:03d}.npz", allow_pickle=True) as z:
            st = fit_stats(z, S, False)
        rows.append(dict(family=r.family, method=r.method, seed=r.seed, mode=mode, t=t,
                         n_pred_active=int(rr[rr.t == t].n_pred_active.iloc[0]), **st))
cd = pd.DataFrame(rows)
cd.to_csv(TAB / "collapse_draws_AL.csv", index=False)
print("\nall-active vs sparse readouts, additive-lengthscale cells:\n",
      cd[["family", "method", "seed", "mode", "t", "n_pred_active", "status", "outputscale", "noise", "R2", "tausq",
          "native_on_median", "native_off_median", "ell_on_median", "ell_off_median"]].round(4).to_string(index=False))
print("\nDONE")
