#!/usr/bin/env python
"""Follow-up tables (read-only on runs/, runs_r2d2/; needs compute.py's and compute_draws.py's tables/).

1. Parameterization contrasts within each structure, on y = log10(max(r_199, 1e-8)): P_add = y_AA - y_AL and
   P_prod = y_PA - y_PL per (family, seed), per prior family; per family the median, Wilcoxon p and sign
   count; pooled over the 80 (family, seed) units a percentile bootstrap of the mean and the median.
2. Brief P1b on anti_aligned without the rank-6 coordinate (share 0.03, at the deflated threshold).
3. Re-scored active sets at t = 199 from the retained draws (no refit):
   - amplitude cells: the share a_sq_i / (1 - noise) is in the units of the design-standardized target; the
     label shares are in units of Var_nu f = 1, i.e. about y_std^2 times larger. "rescaled" multiplies the
     model share by y_std(t = 199)^2 before the 0.02 threshold.
   - additive-lengthscale cells: the component variance under nu is outputscale * v(ell_i) (the kernel is
     outputscale * sum_i k~_i, unnormalized); "scaled" thresholds outputscale * v(ell_i) / (1 - noise) at 0.02
     (model units) and "scaled+rescaled" also multiplies by y_std^2. The native rule thresholds rho_i alone.
   - every cell: sobol_hat > 0.02 at the last sobol readout (the parameterization-neutral share).
   Detection = the fraction of the 16 draws above the threshold > 0.5, as p_active.
4. The all-active readouts (>= 50 declared active) of the additive-lengthscale cells, by their median off-S
   rho: just inside the cutoff (rho_off < 1, ell_off > 1) or rough everywhere (rho_off >= 10, ell_off < 0.32).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss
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
N_BOOT = 10_000


def run_dir(fam, m, s):
    return REPO / ("runs_r2d2" if m.endswith("_r2d2") else "runs") / fam / m / f"seed{s}"


def prf(pred, truth):
    tp = int((pred & truth).sum()); fp = int((pred & ~truth).sum()); fn = int((~pred & truth).sum())
    p = tp / (tp + fp) if tp + fp else np.nan
    r = tp / (tp + fn)
    f1 = 2 * p * r / (p + r) if (tp + fp) and (p + r) > 0 else 0.0
    return p, r, f1, tp + fp


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(stats.spearmanr(a, b).statistic)


# ------------------------------------------------------------------ 1. parameterization contrasts within a structure
runs = pd.read_csv(TAB / "per_run_last_readout.csv", dtype={"seed": str})
W = runs.pivot_table(index=["family", "seed"], columns="method", values="y_199")
rows, pooled = [], []
units = list(W.index)
bidx = np.random.default_rng(0).integers(0, len(units), size=(N_BOOT, len(units)))
for pf, sfx in (("HC", ""), ("R2D2", "_r2d2")):
    C = pd.DataFrame(index=W.index)
    C["P_add"] = W["additive-amplitude" + sfx] - W["additive-lengthscale" + sfx]
    C["P_prod"] = W["product-amplitude" + sfx] - W["product-lengthscale" + sfx]
    C["S_len"] = W["additive-lengthscale" + sfx] - W["product-lengthscale" + sfx]
    C["S_amp"] = W["additive-amplitude" + sfx] - W["product-amplitude" + sfx]
    for col in C.columns:
        for fam in FAMILIES:
            d = C.loc[fam, col].values
            rows.append(dict(prior_family=pf, contrast=col, family=fam, n=len(d), median=float(np.median(d)),
                             mean=float(d.mean()), n_negative=int((d < 0).sum()), n_positive=int((d > 0).sum()),
                             wilcoxon_p=float(stats.wilcoxon(d).pvalue)))
        v = C[col].values
        bmean = v[bidx].mean(1)
        bmed = np.median(v[bidx], axis=1)
        pooled.append(dict(prior_family=pf, contrast=col, n_units=len(v), median=float(np.median(v)), mean=float(v.mean()),
                           mean_lo90=float(np.quantile(bmean, 0.05)), mean_hi90=float(np.quantile(bmean, 0.95)),
                           mean_lo95=float(np.quantile(bmean, 0.025)), mean_hi95=float(np.quantile(bmean, 0.975)),
                           median_lo90=float(np.quantile(bmed, 0.05)), median_hi90=float(np.quantile(bmed, 0.95)),
                           n_families_median_negative=int(sum(np.median(C.loc[f, col].values) < 0 for f in FAMILIES)),
                           wilcoxon_p_80=float(stats.wilcoxon(v).pvalue)))
pc = pd.DataFrame(rows)
pc.to_csv(TAB / "within_structure_contrasts_by_family.csv", index=False)
pp = pd.DataFrame(pooled)
pp.to_csv(TAB / "within_structure_contrasts_pooled.csv", index=False)
print("within-structure contrasts, medians by family (negative = amplitude better for P_*, additive better for S_*):")
print(pc.pivot_table(index=["prior_family", "contrast"], columns="family", values="median").round(3).to_string())
print(pc[pc.contrast.isin(["P_add", "P_prod"])].pivot_table(index=["prior_family", "contrast"], columns="family",
                                                             values="wilcoxon_p").round(4).to_string())
print("\npooled over 80 units:\n", pp.round(4).to_string(index=False))

# ------------------------------------------------------------------ 2. P1b on anti_aligned without rank 6
co = pd.read_csv(TAB / "per_coordinate_last_readout.csv", dtype={"seed": str})
aa = co[(co.family == "anti_aligned") & (co["rank"] <= 4)]
rows = []
for (m, s), g in aa.groupby(["method", "seed"]):
    rows.append(dict(method=m, seed=s, rho_native_s=spearman(g.native_median, g.s), rho_native_g=spearman(g.native_median, g.g),
                     rho_native_ell=spearman(g.native_median, g.ell), rho_sobol_s=spearman(g.sobol_hat, g.s)))
r5 = pd.DataFrame(rows)
r5.to_csv(TAB / "anti_aligned_ranks1to5_spearman_per_run.csv", index=False)
r5s = r5.groupby("method").agg(rho_native_s_median=("rho_native_s", "median"), rho_native_g_median=("rho_native_g", "median"),
                               rho_native_ell_median=("rho_native_ell", "median"), rho_sobol_s_median=("rho_sobol_s", "median"),
                               frac_native_s_gt_0_8=("rho_native_s", lambda x: float((x > 0.8).mean())),
                               frac_native_g_gt_s=("rho_native_g", lambda x: float((x > r5.loc[x.index, "rho_native_s"]).mean()))).reset_index()
r5s.to_csv(TAB / "anti_aligned_ranks1to5_spearman_summary.csv", index=False)
print("\nanti_aligned, ranks 1-5 only (shares 0.35 ... 0.07):\n", r5s.round(3).to_string(index=False))

# ------------------------------------------------------------------ 3. re-scored active sets at t = 199
n, w = leggauss(64)
tq, wq = 0.5 * (n + 1), 0.5 * w


def k52(r):
    s5 = np.sqrt(5.0) * r
    return (1 + s5 + s5 * s5 / 3) * np.exp(-s5)


def v_exact(ell):
    return 1.0 - float(wq @ k52(np.abs(tq[:, None] - tq[None, :]) / ell) @ wq)


LOG_ELL = np.linspace(np.log(1e-4), np.log(1e5), 4001)
LOG_V = np.log(np.array([max(v_exact(np.exp(le)), 1e-300) for le in LOG_ELL]))
assert abs(v_exact(0.5) - 0.282) < 1e-3


def v_of(ell):
    return np.exp(np.interp(np.log(np.clip(ell, 1e-4, 1e5)), LOG_ELL, LOG_V))


ystd = pd.read_csv(TAB / "regret_on_t_grid.csv", dtype={"seed": str})
ystd = ystd[ystd.t == 199].set_index(["family", "method", "seed"]).y_std
rows = []
for fam in FAMILIES:
    for m in CELLS:
        for s in SEEDS:
            d = run_dir(fam, m, s)
            S = sorted(int(c) for c in json.loads((d / "manifest.json").read_text())["objective"]["S"])
            truth = np.zeros(100, bool); truth[S] = True
            ys2 = float(ystd.loc[(fam, m, s)]) ** 2
            c = pd.read_csv(d / "coords.csv")
            last = c[c.t == c.t.max()].sort_values("i")
            cs = c[c.sobol_hat.notna()]
            cs = cs[cs.t == cs.t.max()].sort_values("i")
            rec = dict(family=fam, method=m, seed=s, y_std_sq=ys2)
            pr = prf(last.p_active.values > 0.5, truth)
            rec.update(native_precision=pr[0], native_recall=pr[1], native_f1=pr[2], native_n_pred=pr[3])
            pr = prf(cs.sobol_hat.values > ACTIVE_EPS, truth)
            rec.update(sobol_precision=pr[0], sobol_recall=pr[1], sobol_f1=pr[2], sobol_n_pred=pr[3])
            with np.load(d / "samples" / "t199.npz", allow_pickle=True) as z:
                noise = np.asarray(z["noise"], float).reshape(-1, 1)
                if "amplitude" in m:
                    share = np.asarray(z["a_sq"], float) / (1.0 - noise)
                    for tag, sh in (("rescaled", share * ys2),):
                        pr = prf(np.mean(sh > ACTIVE_EPS, axis=0) > 0.5, truth)
                        rec.update({f"{tag}_precision": pr[0], f"{tag}_recall": pr[1], f"{tag}_f1": pr[2], f"{tag}_n_pred": pr[3]})
                elif m.startswith("additive-lengthscale"):
                    rho = np.asarray(z["kernel_inv_length_sq"], float)
                    var = np.asarray(z["outputscale"], float).reshape(-1, 1) * v_of(rho ** -0.5)
                    share = var / (1.0 - noise)
                    for tag, sh in (("scaled", share), ("scaled_rescaled", share * ys2)):
                        pr = prf(np.mean(sh > ACTIVE_EPS, axis=0) > 0.5, truth)
                        rec.update({f"{tag}_precision": pr[0], f"{tag}_recall": pr[1], f"{tag}_f1": pr[2], f"{tag}_n_pred": pr[3]})
                    med = np.median(share, axis=0)
                    order = np.argsort(-med, kind="stable"); hits = truth[order].astype(float)
                    rec["scaled_ap"] = float(((np.cumsum(hits) / np.arange(1, 101)) * hits).sum() / hits.sum())
            rows.append(rec)
    print("rescore", fam, flush=True)
rs = pd.DataFrame(rows)
rs.to_csv(TAB / "rescored_active_sets_per_run.csv", index=False)
cols = [c for c in rs.columns if c.endswith(("_precision", "_recall", "_f1", "_n_pred", "_ap"))]
rss = rs.groupby("method")[cols].agg(lambda x: float(np.nanmean(x))).reset_index()
rss.to_csv(TAB / "rescored_active_sets_by_cell.csv", index=False)
rsf = rs.groupby(["method", "family"])[cols].agg(lambda x: float(np.nanmean(x))).reset_index()
rsf.to_csv(TAB / "rescored_active_sets_by_cell_family.csv", index=False)
pd.set_option("display.width", 250)
print("\nre-scored active sets at t = 199, mean over runs (native = p_active > 0.5 as recorded):\n",
      rss.round(3).to_string(index=False))

# ------------------------------------------------------------------ 4. kinds of all-active readout in the additive-lengthscale cells
ro = pd.read_csv(TAB / "readouts_all_t.csv.gz", dtype={"seed": str})
al = ro[ro.method.isin(["additive-lengthscale", "additive-lengthscale_r2d2"]) & (ro.n_pred_active >= 50)].copy()
al["kind"] = pd.cut(al.native_false_median, [0, 1.0, 10.0, np.inf], right=False,
                    labels=["off-S rho < 1 (ell_off > 1)", "1 <= off-S rho < 10", "off-S rho >= 10 (ell_off < 0.32)"])
kinds = al.groupby(["method", "kind"], observed=False).agg(readouts=("t", "size"),
                                                           status_ok=("status", lambda x: int((x == "ok").sum())),
                                                           median_n_pred_active=("n_pred_active", "median")).reset_index()
kinds.to_csv(TAB / "all_active_readout_kinds_AL.csv", index=False)
print("\nall-active readouts (>= 50 active) of the additive-lengthscale cells, by median off-S rho:\n", kinds.to_string(index=False))
print("\nDONE3")
