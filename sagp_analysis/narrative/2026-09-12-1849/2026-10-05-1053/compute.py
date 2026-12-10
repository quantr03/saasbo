#!/usr/bin/env python
"""Narrative-support tables for the sagp study at full scope: 8 objective families x 11 methods x 10
seeds (4 half-Cauchy cells, their 4 R2-D2 twins, sobol, dsp_map, oracle_S).

Read-only on runs/, runs_r2d2/ and the stage-4 snapshot; writes tables/ under the narrative dir given as
argv[1]. Definitions follow the snapshot's analyze.py: y = log10(max(r, 1e-8)); AP = average precision of
ranking the 100 coordinates by a score (NaN ranks last, stable ties); "detected" = p_active > 0.5; the
last readout is coords.csv's largest t, and sobol_hat comes from the last t that has one. The first
narrative's definitions (2026-09-12-1849/compute*.py) are kept where a table continues one of its tables.
Needs tables/labels_per_coordinate.csv (compute_labels.py) and tables/eps_constants.json (compute_eps.py).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path("/scratch/work/tranq8/saasbo")
ROOTS = [REPO / "runs", REPO / "runs_r2d2"]
SNAP = REPO / "sagp_analysis" / "r2d2" / "2026-10-02-1420"
OUT = Path(sys.argv[1])
TAB = OUT / "tables"
EPS = json.load(open(TAB / "eps_constants.json"))
RHO_EPS = EPS["RHO_EPS"]

FAMILIES = ["aligned3", "aligned10", "anti_aligned", "decoupled",
            "interaction_g0.00", "interaction_g0.25", "interaction_g0.50", "interaction_g0.75"]
GAMMA = {"interaction_g0.00": 0.0, "interaction_g0.25": 0.25, "interaction_g0.50": 0.5, "interaction_g0.75": 0.75}
HC_CELLS = ["product-lengthscale", "additive-lengthscale", "product-amplitude", "additive-amplitude"]
R2_CELLS = [c + "_r2d2" for c in HC_CELLS]
CELLS = HC_CELLS + R2_CELLS
REFS = ["sobol", "dsp_map", "oracle_S"]
METHODS = CELLS + REFS
MODELS = CELLS + ["dsp_map", "oracle_S"]
SHORT = {"product-lengthscale": "PL", "additive-lengthscale": "AL", "product-amplitude": "PA",
         "additive-amplitude": "AA", "sobol": "sobol", "dsp_map": "dsp_map", "oracle_S": "oracle_S"}
SHORT.update({c + "_r2d2": SHORT[c] + "-R2" for c in HC_CELLS})
SEEDS = [f"{s:02d}" for s in range(10)]
FLOOR = 1e-8
N_BOOT = 10_000
T_GRID = [20, 25, 50, 75, 100, 125, 150, 175, 199]


def ylog(r):
    return np.log10(np.maximum(np.asarray(r, float), FLOOR))


def run_dir(fam, m, s):
    root = ROOTS[1] if m.endswith("_r2d2") else ROOTS[0]
    d = root / fam / m / f"seed{s}"
    assert (d / "iterations.csv").exists(), d
    return d


def ap_rows(M, truth):
    """AP of each row of M (T x D) against truth (D,), NaN ranked last, stable ties (analyze.py's)."""
    M = np.where(np.isnan(M), -np.inf, M)
    order = np.argsort(-M, axis=1, kind="stable")
    hits = truth[order].astype(float)
    prec = np.cumsum(hits, axis=1) / np.arange(1, M.shape[1] + 1)
    return (prec * hits).sum(1) / hits.sum(1)


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return np.nan
    return float(stats.spearmanr(a[ok], b[ok]).statistic)


def save(df, name):
    df.to_csv(TAB / f"{name}.csv", index=False)
    return df


labels = pd.read_csv(TAB / "labels_per_coordinate.csv", dtype={"seed": str})
LAB = {(r.family, r.seed, int(r.coord)): r for r in labels.itertuples(index=False)}
S_OF = {k: sorted(int(c) for c in g.coord) for k, g in labels.groupby(["family", "seed"])}

# ================================================================== one pass over every run
coord_rows, run_rows, readout_rows, traj_rows, late_rows, dsp_rows, best_rows, iter_t = [], [], [], [], [], [], [], []
for fam in FAMILIES:
    for m in METHODS:
        for s in SEEDS:
            d = run_dir(fam, m, s)
            it = pd.read_csv(d / "iterations.csv", float_precision="round_trip")
            man = json.loads((d / "manifest.json").read_text())
            S = sorted(int(c) for c in man["objective"]["S"])
            assert S == S_OF[(fam, s)], (fam, m, s)
            truth = np.zeros(100, bool)
            truth[S] = True
            assert len(it) == 180 and it.t.min() == 20 and it.t.max() == 199
            # regret on the t grid (for Delta over t), y_std and status per t
            for t in T_GRID:
                r = it.loc[it.t == t].iloc[0]
                iter_t.append(dict(family=fam, method=m, seed=s, t=t, regret=float(r.regret), y=float(ylog(r.regret)),
                                   y_std=float(r.y_std), status=r.status))
            # incumbent among the BO queries (the first narrative's definition) and its box-boundary coordinates
            X = it[[f"x_{i}" for i in range(100)]].values.astype(float)
            b = int(it.f.values.argmax())
            xb = X[b]
            at_bound = (xb <= 1e-9) | (xb >= 1 - 1e-9)
            best_rows.append(dict(family=fam, method=m, seed=s, t_best=int(it.t.values[b]), f_best=float(it.f.values[b]),
                                  regret=float(it.regret.values[-1]), n_S=len(S), n_S_at_bound=int(at_bound[S].sum()),
                                  n_all_at_bound=int(at_bound.sum()), x_best=" ".join(f"{v:.10g}" for v in xb)))
            # near-duplicate late queries: within 1e-2 in max-norm (all 100 coordinates) of an earlier BO query
            if m != "sobol":
                tt = it.t.values
                late = np.where(tt >= 100)[0]
                n_dup = sum(np.max(np.abs(X[:i] - X[i]), axis=1).min() < 1e-2 for i in late)
                late_rows.append(dict(family=fam, method=m, seed=s, n_late=len(late), n_near_dup=int(n_dup),
                                      frac_late_near_duplicate=n_dup / len(late)))
            if m == "dsp_map":
                reason = it.reason.fillna("")
                exc = it.t[reason.str.startswith("exception:")].tolist()
                adam = it.t[reason.str.contains("Adam fallback")].tolist()
                dsp_rows.append(dict(family=fam, seed=s, n_exception=len(exc), exception_t=" ".join(map(str, exc)),
                                     n_adam=len(adam), first_exception_t=min(exc) if exc else -1))
            run_rows_base = dict(family=fam, method=m, seed=s, regret_199=float(it.regret.values[-1]),
                                 y_199=float(ylog(it.regret.values[-1])), y_std_199=float(it.y_std.values[-1]),
                                 status_199=it.status.values[-1])
            if m not in MODELS:
                run_rows.append(run_rows_base)
                continue
            co = pd.read_csv(d / "coords.csv")
            co = co.sort_values(["t", "i"], kind="stable")
            ts = co.t.unique()
            assert (co.groupby("t").size() == 100).all()
            NAT = co.native_median.values.reshape(len(ts), 100)
            PA = co.p_active.values.reshape(len(ts), 100)
            SOB = co.sobol_hat.values.reshape(len(ts), 100)
            npred = (PA > 0.5).sum(1)
            apn = ap_rows(NAT, truth)
            status_t = dict(zip(it.t.values, it.status.values))
            for j, t in enumerate(ts):
                readout_rows.append(dict(family=fam, method=m, seed=s, t=int(t), n_pred_active=int(npred[j]),
                                         ap_native=float(apn[j]), status=status_t.get(int(t), ""),
                                         native_true_median=float(np.median(NAT[j, truth])),
                                         native_false_median=float(np.median(NAT[j, ~truth])),
                                         native_false_max=float(NAT[j, ~truth].max())))
            jl = len(ts) - 1
            js = max(j for j in range(len(ts)) if not np.all(np.isnan(SOB[j])))
            nat, pa, sob = NAT[jl], PA[jl], SOB[js]
            nat_rank = stats.rankdata(-np.nan_to_num(nat, nan=-np.inf), method="min")
            sob_rank = stats.rankdata(-np.nan_to_num(sob, nan=-np.inf), method="min")
            ap_sob = float(ap_rows(sob[None, :], truth)[0])
            for c in S:
                L = LAB[(fam, s, c)]
                coord_rows.append(dict(family=fam, method=m, seed=s, t=int(ts[jl]), t_sobol=int(ts[js]), coord=c,
                                       rank=int(L.rank), s=float(L.s), ell=float(L.ell), g=float(L.g),
                                       pair_partner=int(L.pair_partner), native_median=float(nat[c]),
                                       p_active=float(pa[c]), sobol_hat=float(sob[c]), native_rank=int(nat_rank[c]),
                                       sobol_rank=int(sob_rank[c]), detected=bool(pa[c] > 0.5),
                                       topS_native=bool(nat_rank[c] <= len(S)), topS_sobol=bool(sob_rank[c] <= len(S))))
            off = ~truth
            run_rows.append(dict(run_rows_base, t_readout=int(ts[jl]), ap_native=float(apn[jl]), ap_sobol=ap_sob,
                                 n_pred_active=int(npred[jl]), n_true_detected=int((pa[S] > 0.5).sum()),
                                 n_off_p_gt_0_5=int((pa[off] > 0.5).sum()), native_off_max=float(nat[off].max()),
                                 native_off_median=float(np.median(nat[off])), native_on_min=float(nat[S].min()),
                                 native_on_median=float(np.median(nat[S]))))
            print(fam, m, s, "done", flush=True)

coords = save(pd.DataFrame(coord_rows), "per_coordinate_last_readout")
runs = save(pd.DataFrame(run_rows), "per_run_last_readout")
readouts = pd.DataFrame(readout_rows)
readouts.to_csv(TAB / "readouts_all_t.csv.gz", index=False)
itt = save(pd.DataFrame(iter_t), "regret_on_t_grid")
best = save(pd.DataFrame(best_rows), "incumbent_per_run")
late = save(pd.DataFrame(late_rows), "near_duplicate_queries_per_run")
dsp = save(pd.DataFrame(dsp_rows), "dsp_map_fallbacks")

# ================================================================== 0. self-checks against the snapshot
snap_id = pd.read_csv(SNAP / "tables" / "identification_per_run.csv", dtype={"seed": str})
snap_fr = pd.read_csv(SNAP / "tables" / "final_regret_per_run.csv", dtype={"seed": str})
j = runs.merge(snap_id[["family", "method", "seed", "ap_native", "ap_sobol", "n_pred_active"]], on=["family", "method", "seed"],
               suffixes=("", "_snap"), how="inner")
j2 = runs.merge(snap_fr[["family", "method", "seed", "y"]], on=["family", "method", "seed"], how="inner")
checks = pd.DataFrame([
    dict(check="ap_native vs snapshot identification_per_run", n=len(j), max_abs_diff=float((j.ap_native - j.ap_native_snap).abs().max())),
    dict(check="ap_sobol vs snapshot identification_per_run", n=len(j), max_abs_diff=float((j.ap_sobol - j.ap_sobol_snap).abs().max())),
    dict(check="n_pred_active vs snapshot identification_per_run", n=len(j), max_abs_diff=float((j.n_pred_active - j.n_pred_active_snap).abs().max())),
    dict(check="y_199 vs snapshot final_regret_per_run", n=len(j2), max_abs_diff=float((j2.y_199 - j2.y).abs().max())),
])
save(checks, "self_checks_vs_snapshot")
print(checks.to_string(index=False))

# ================================================================== 1. degenerate (all-active) readouts, every cell and family
g = readouts.groupby(["family", "method", "seed"])
scan_rows = []
for (fam, m, s), r in g:
    bad = r[r.n_pred_active >= 50]
    late_r = r[r.t >= 100]
    scan_rows.append(dict(family=fam, method=m, seed=s, n_readouts=len(r), n_readouts_ge50_active=len(bad),
                          n_readouts_ge90_active=int((r.n_pred_active >= 90).sum()),
                          n_ge50_status_ok=int((bad.status == "ok").sum()),
                          first_t_ge50=int(bad.t.min()) if len(bad) else -1, last_t_ge50=int(bad.t.max()) if len(bad) else -1,
                          max_n_pred_active=int(r.n_pred_active.max()), n_pred_active_t_last=int(r.n_pred_active.iloc[-1]),
                          ap_t_last=float(r.ap_native.iloc[-1]),
                          n_readouts_t_ge_100_ap_lt_0_3=int((late_r.ap_native < 0.3).sum())))
scan = save(pd.DataFrame(scan_rows), "degenerate_scan_all_runs")
flag = save(scan[(scan.n_readouts_ge50_active > 0) | (scan.n_readouts_t_ge_100_ap_lt_0_3 > 0)], "degenerate_scan_flagged")
summ = scan.groupby(["method", "family"]).agg(
    runs=("seed", "size"), runs_any_ge50=("n_readouts_ge50_active", lambda x: int((x > 0).sum())),
    runs_ge50_at_t_last=("n_pred_active_t_last", lambda x: int((x >= 50).sum())),
    readouts_ge50=("n_readouts_ge50_active", "sum"), readouts_ge50_status_ok=("n_ge50_status_ok", "sum"),
    readouts_ge90=("n_readouts_ge90_active", "sum"), readouts_total=("n_readouts", "sum"),
    median_first_t_ge50=("first_t_ge50", lambda x: float(np.median(x[x >= 0])) if (x >= 0).any() else np.nan),
    min_first_t_ge50=("first_t_ge50", lambda x: int(x[x >= 0].min()) if (x >= 0).any() else -1)).reset_index()
summ = save(summ[summ.runs_any_ge50 > 0], "degenerate_scan_summary")
print("\ndegenerate readouts (>= 50 of 100 declared active), by method and family:\n", summ.to_string(index=False))
# trajectories of every flagged additive-lengthscale run (both prior families)
fl = flag[flag.method.isin(["additive-lengthscale", "additive-lengthscale_r2d2"])][["family", "method", "seed"]]
traj = readouts.merge(fl, on=["family", "method", "seed"])
traj.to_csv(TAB / "degenerate_trajectories_AL.csv.gz", index=False)
# the readout-level probability of the mode, late in the run, per AL cell and family
lt = readouts[(readouts.t >= 100) & readouts.method.isin(["additive-lengthscale", "additive-lengthscale_r2d2"])]
save(lt.groupby(["method", "family"]).agg(readouts=("t", "size"),
                                         frac_ge50=("n_pred_active", lambda x: float((x >= 50).mean())),
                                         median_n_pred_active=("n_pred_active", "median")).reset_index(),
     "degenerate_rate_t_ge_100_AL")

# ================================================================== 2. native score / p_active on and off the true S (all 8 families)
q = lambda p: (lambda x: float(np.quantile(x, p)))  # noqa: E731
on = coords[coords.method.isin(CELLS)].groupby(["method", "family"]).agg(
    n_coords=("coord", "size"), native_q10=("native_median", q(0.1)), native_median=("native_median", "median"),
    native_q90=("native_median", q(0.9)), p_active_median=("p_active", "median"),
    frac_detected=("detected", "mean"), sobol_median=("sobol_hat", "median")).reset_index()
save(on, "native_on_true_S_summary")
offs = runs[runs.method.isin(MODELS)].groupby(["method", "family"]).agg(
    native_off_max_median=("native_off_max", "median"), native_off_max_max=("native_off_max", "max"),
    native_on_median_median=("native_on_median", "median"),
    runs_with_false_positive=("n_off_p_gt_0_5", lambda x: int((x > 0).sum())), false_positives_total=("n_off_p_gt_0_5", "sum"),
    n_pred_active_median=("n_pred_active", "median"), n_pred_active_max=("n_pred_active", "max")).reset_index()
save(offs, "native_off_S_summary")
print("\nfalse positives at the last readout (runs with any / total), cells:\n",
      offs[offs.method.isin(CELLS)].pivot(index="family", columns="method", values="runs_with_false_positive").to_string())

# ================================================================== 3. y_std at t = 199 (the share threshold's units), cells
ys = runs[runs.method.isin(CELLS)].assign(y_std_sq=lambda d: d.y_std_199 ** 2)
yss = ys.groupby(["family", "method"]).agg(mean_y_std=("y_std_199", "mean"), mean_y_std_sq=("y_std_sq", "mean"),
                                           min_y_std=("y_std_199", "min"), max_y_std=("y_std_199", "max")).reset_index()
save(yss, "y_std_final_summary")
fam_share = labels.groupby("family").s.agg(["min", "max"]).rename(columns={"min": "s_min", "max": "s_max"}).reset_index()
yfam = ys[ys.method.isin(HC_CELLS)].groupby("family").agg(y_std_sq_lo=("y_std_sq", lambda x: float(x.min())),
                                                          y_std_sq_mean=("y_std_sq", "mean"),
                                                          y_std_sq_hi=("y_std_sq", lambda x: float(x.max()))).reset_index()
yfam = yfam.merge(fam_share, on="family")
yfam["deflated_s_min"] = yfam.s_min / yfam.y_std_sq_mean
yfam["deflated_s_max"] = yfam.s_max / yfam.y_std_sq_mean
save(yfam, "deflated_shares_by_family")
print("\nthreshold units: label shares divided by the mean y_std^2 at t = 199 (HC cells):\n", yfam.round(4).to_string(index=False))

# ================================================================== 4. near-duplicate late queries, incumbents on the boundary, identical regret
nds = late.groupby(["family", "method"]).frac_late_near_duplicate.mean().unstack()
nds.to_csv(TAB / "near_duplicate_queries_summary.csv")
print("\nfraction of queries at t >= 100 within 1e-2 (max-norm) of an earlier query, mean over seeds:\n", nds.round(3).to_string())
bs = best.groupby(["family", "method"]).apply(
    lambda d: pd.Series(dict(mean_frac_S_at_bound=float(d.n_S_at_bound.sum() / d.n_S.sum()),
                             median_t_best=float(d.t_best.median()))), include_groups=False).reset_index()
save(bs, "incumbent_boundary_summary")
dup = []
for (fam, s), gg in best.groupby(["family", "seed"]):
    gg = gg.sort_values("regret").reset_index(drop=True)
    for a in range(len(gg)):
        for b2 in range(a + 1, len(gg)):
            A, B = gg.iloc[a], gg.iloc[b2]
            if abs(A.regret - B.regret) <= 1e-12 * max(1.0, abs(A.regret)):
                xa = np.array(A.x_best.split(), float)
                xb = np.array(B.x_best.split(), float)
                S = S_OF[(fam, s)]
                dup.append(dict(family=fam, seed=s, method_a=A.method, method_b=B.method, regret=A.regret,
                                t_best_a=A.t_best, t_best_b=B.t_best, max_abs_dx_all=float(np.abs(xa - xb).max()),
                                max_abs_dx_on_S=float(np.abs(xa[S] - xb[S]).max()), n_S_at_bound_a=int(A.n_S_at_bound)))
save(pd.DataFrame(dup), "identical_regret_pairs")
print("\nidentical final regret pairs:\n", pd.DataFrame(dup).to_string(index=False) if dup else "none")

# ================================================================== 5. dsp_map fallbacks per family
dsf = dsp.groupby("family").agg(exception_rows=("n_exception", "sum"), adam_rows=("n_adam", "sum"),
                                min_exception_t=("first_exception_t", lambda x: int(x[x >= 0].min()) if (x >= 0).any() else -1)).reset_index()
save(dsf, "dsp_map_fallbacks_summary")
print("\ndsp_map fallbacks:\n", dsf.to_string(index=False))

# ================================================================== 6. lock-on times (median AP / F1 over seeds, from the snapshot)
v = pd.read_csv(SNAP / "tables" / "identification_vs_t_median.csv")
rows = []
for (fam, m), gg in v.groupby(["family", "method"]):
    gg = gg.sort_values("t")

    def first(col, thr):
        h = gg[gg[col] >= thr]
        return int(h.t.iloc[0]) if len(h) else -1

    rows.append(dict(family=fam, method=m, first_t_ap_ge_0_9=first("ap_native", 0.9), first_t_f1_ge_0_8=first("f1", 0.8),
                     ap_t199=float(gg.ap_native.iloc[-1]), f1_t199=float(gg.f1.iloc[-1]), ap_max=float(gg.ap_native.max()),
                     t_of_ap_max=int(gg.t.iloc[int(np.argmax(gg.ap_native.values))])))
save(pd.DataFrame(rows), "lockon_times")

# ================================================================== 7. identification vs final regret, within family and method
sp_rows = []
for (fam, m), gg in runs[runs.method.isin(MODELS)].groupby(["family", "method"]):
    sp_rows.append(dict(family=fam, method=m, n=len(gg), spearman_ap_native_vs_y=spearman(gg.ap_native, gg.y_199),
                        spearman_ap_sobol_vs_y=spearman(gg.ap_sobol, gg.y_199)))
save(pd.DataFrame(sp_rows), "regret_vs_identification_spearman")

# ================================================================== 8. the interaction sweep: structure contrasts against gamma, gamma*
fr = runs[["family", "method", "seed", "y_199"]]
W = fr.pivot_table(index=["family", "seed"], columns="method", values="y_199")


def contrasts(pf):
    sfx = "" if pf == "HC" else "_r2d2"
    c = pd.DataFrame(index=W.index)
    c["S_len"] = W["additive-lengthscale" + sfx] - W["product-lengthscale" + sfx]
    c["S_amp"] = W["additive-amplitude" + sfx] - W["product-amplitude" + sfx]
    c["S"] = 0.5 * (c.S_len + c.S_amp)
    c["AA_minus_oracle"] = W["additive-amplitude" + sfx] - W["oracle_S"]
    c["AL_minus_oracle"] = W["additive-lengthscale" + sfx] - W["oracle_S"]
    c["PA_minus_oracle"] = W["product-amplitude" + sfx] - W["oracle_S"]
    c["PL_minus_oracle"] = W["product-lengthscale" + sfx] - W["oracle_S"]
    c["AA_minus_dsp"] = W["additive-amplitude" + sfx] - W["dsp_map"]
    c["AL_minus_dsp"] = W["additive-lengthscale" + sfx] - W["dsp_map"]
    return c.reset_index()


GAM = list(GAMMA)
gvals = np.array([GAMMA[f] for f in GAM])


def crossing(med):
    """Smallest gamma at which the median contrast reaches 0 from below, by linear interpolation; -inf if it
    is already >= 0 at gamma = 0, +inf if it stays below 0 up to 0.75."""
    if med[0] >= 0:
        return -np.inf
    for k in range(1, len(med)):
        if med[k] >= 0:
            return float(gvals[k - 1] + (0 - med[k - 1]) * (gvals[k] - gvals[k - 1]) / (med[k] - med[k - 1]))
    return np.inf


sweep_rows, gstar_rows = [], []
rng = np.random.default_rng(0)
boot_idx = rng.integers(0, 10, size=(N_BOOT, 10))  # resample seeds jointly across gamma (one objective's S, pairs, shapes per seed)
for pf in ("HC", "R2D2"):
    c = contrasts(pf)
    c = c[c.family.isin(GAM)]
    for col in ["S_len", "S_amp", "S", "AA_minus_oracle", "AL_minus_oracle", "PA_minus_oracle", "PL_minus_oracle",
                "AA_minus_dsp", "AL_minus_dsp"]:
        M = np.vstack([c[c.family == f].sort_values("seed")[col].values for f in GAM])  # (4 gamma, 10 seeds)
        med = np.median(M, axis=1)
        bmed = np.median(M[:, boot_idx], axis=2)  # (4, N_BOOT)
        for k, f in enumerate(GAM):
            d = M[k]
            sweep_rows.append(dict(prior_family=pf, contrast=col, family=f, gamma=GAMMA[f], n=len(d), median=float(med[k]),
                                   mean=float(d.mean()), lo90=float(np.quantile(bmed[k], 0.05)),
                                   hi90=float(np.quantile(bmed[k], 0.95)), n_negative=int((d < 0).sum()),
                                   wilcoxon_p=float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else np.nan))
        if col in ("S_len", "S_amp", "S"):
            gs = crossing(med)
            bg = np.array([crossing(bmed[:, b]) for b in range(N_BOOT)])
            fin = bg[np.isfinite(bg)]
            gstar_rows.append(dict(prior_family=pf, contrast=col, gamma_star=gs,
                                   frac_boot_le_0=float(np.mean(bg == -np.inf)), frac_boot_gt_0_75=float(np.mean(bg == np.inf)),
                                   boot_q05=float(np.quantile(np.where(np.isfinite(bg), bg, np.where(bg < 0, -0.01, 0.76)), 0.05)),
                                   boot_q50=float(np.quantile(np.where(np.isfinite(bg), bg, np.where(bg < 0, -0.01, 0.76)), 0.5)),
                                   boot_q95=float(np.quantile(np.where(np.isfinite(bg), bg, np.where(bg < 0, -0.01, 0.76)), 0.95)),
                                   n_finite=int(len(fin))))
sweep = save(pd.DataFrame(sweep_rows), "interaction_sweep_contrasts")
gstar = save(pd.DataFrame(gstar_rows), "interaction_sweep_gamma_star")
print("\ninteraction sweep, median structure contrasts (additive minus product, log10 regret):\n",
      sweep[sweep.contrast.isin(["S_len", "S_amp", "S"])].pivot_table(index=["prior_family", "contrast"], columns="gamma",
                                                                          values="median").round(3).to_string())
print("\ngamma* (zero crossing of the median contrast; -inf: no additive advantage even at gamma 0):\n", gstar.to_string(index=False))

# ================================================================== 9. the prior-family twin difference over t, and against the HC level
itt["prior_family"] = np.where(itt.method.str.endswith("_r2d2"), "R2D2", np.where(itt.method.isin(HC_CELLS), "HC", "ref"))
Yt = itt.pivot_table(index=["family", "seed", "t"], columns="method", values="y")
dt_rows = []
for c2 in R2_CELLS:
    tw = c2.replace("_r2d2", "")
    dd = (Yt[c2] - Yt[tw]).rename("delta").reset_index()
    dd["cell"] = c2
    dt_rows.append(dd)
dt = pd.concat(dt_rows, ignore_index=True)
dt.to_csv(TAB / "twin_delta_on_t_grid.csv", index=False)
units = sorted(set(zip(dt.family, dt.seed)))
uidx = {u: k for k, u in enumerate(units)}
bidx = np.random.default_rng(0).integers(0, len(units), size=(N_BOOT, len(units)))
rows = []
for (c2, t), gg in dt.groupby(["cell", "t"]):
    gg = gg.assign(u=[uidx[(a, b2)] for a, b2 in zip(gg.family, gg.seed)]).sort_values("u")
    vals = gg.delta.values
    bm = np.median(vals[bidx], axis=1)
    rows.append(dict(cell=c2, t=t, n=len(vals), median=float(np.median(vals)), mean=float(vals.mean()),
                     lo90_median=float(np.quantile(bm, 0.05)), hi90_median=float(np.quantile(bm, 0.95)),
                     frac_positive=float((vals > 0).mean())))
save(pd.DataFrame(rows), "twin_delta_over_t_pooled")
save(dt.groupby(["cell", "family", "t"]).delta.median().rename("median_delta").reset_index(), "twin_delta_over_t_by_family")
# Delta at t = 199 against the HC twin's own level (descriptive; Spearman of y_HC with Delta is biased negative by
# construction when y_HC is noisy, so Spearman(y_HC, y_R2D2) and the family-level medians are reported beside it)
d199 = dt[dt.t == 199].copy()
d199["y_hc"] = [Yt.loc[(f, s2, 199), c2.replace("_r2d2", "")] for f, s2, c2 in zip(d199.family, d199.seed, d199.cell)]
d199["y_r2"] = [Yt.loc[(f, s2, 199), c2] for f, s2, c2 in zip(d199.family, d199.seed, d199.cell)]
rows = []
for c2, gg in d199.groupby("cell"):
    fm = gg.groupby("family").agg(y_hc=("y_hc", "median"), delta=("delta", "median"))
    terc = pd.qcut(gg.y_hc, 3, labels=["lowest third of y_HC", "middle third", "highest third"])
    tm = gg.groupby(terc, observed=True).delta.median()
    rows.append(dict(cell=c2, n=len(gg), spearman_yhc_delta=spearman(gg.y_hc, gg.delta),
                     spearman_yhc_yr2=spearman(gg.y_hc, gg.y_r2), spearman_family_median_yhc_delta=spearman(fm.y_hc, fm.delta),
                     median_delta_low_third=float(tm.iloc[0]), median_delta_mid_third=float(tm.iloc[1]),
                     median_delta_high_third=float(tm.iloc[2])))
save(pd.DataFrame(rows), "twin_delta_vs_hc_level")
d199.to_csv(TAB / "twin_delta_t199_per_unit.csv", index=False)

# ================================================================== 10. headroom gate (brief section 4): oracle_S vs dsp_map, per family
rows = []
for fam in FAMILIES:
    Wf = W.loc[fam]
    for a, b2 in [("dsp_map", "oracle_S")] + [("dsp_map", c) for c in CELLS]:
        d = (Wf[a] - Wf[b2]).values  # positive = b2 better than dsp_map
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        rows.append(dict(family=fam, reference="dsp_map", method=b2, n=len(d), mean_gap=float(d.mean()),
                         median_gap=float(np.median(d)), se=se, gap_over_se=float(d.mean() / se) if se > 0 else np.nan,
                         exceeds_2se=bool(d.mean() > 2 * se)))
save(pd.DataFrame(rows), "headroom_vs_dsp_map")

# ================================================================== 11. anti_aligned and decoupled: share versus slope share (brief P1b)
sub = coords[coords.family.isin(["anti_aligned", "decoupled"]) & coords.method.isin(MODELS)].copy()
sub = sub.merge(runs[["family", "method", "seed", "y_std_199"]], on=["family", "method", "seed"])
sub["s_deflated"] = sub.s / sub.y_std_199 ** 2
rows = []
for (fam, m, s), gg in sub.groupby(["family", "method", "seed"]):
    rows.append(dict(family=fam, method=m, seed=s, n=len(gg),
                     rho_native_s=spearman(gg.native_median, gg.s), rho_native_g=spearman(gg.native_median, gg.g),
                     rho_sobol_s=spearman(gg.sobol_hat, gg.s), rho_sobol_g=spearman(gg.sobol_hat, gg.g),
                     rho_native_ell=spearman(gg.native_median, gg.ell), rho_native_sobol=spearman(gg.native_median, gg.sobol_hat)))
rs = save(pd.DataFrame(rows), "share_vs_slope_spearman_per_run")
rss = rs.groupby(["family", "method"]).agg(
    n_runs=("seed", "size"), rho_native_s_median=("rho_native_s", "median"), rho_native_g_median=("rho_native_g", "median"),
    rho_sobol_s_median=("rho_sobol_s", "median"), rho_sobol_g_median=("rho_sobol_g", "median"),
    frac_native_s_gt_0_8=("rho_native_s", lambda x: float((x > 0.8).mean())),
    frac_native_g_gt_s=("rho_native_g", lambda x: float((x > rs.loc[x.index, "rho_native_s"]).mean())),
    frac_sobol_s_gt_0_8=("rho_sobol_s", lambda x: float((x > 0.8).mean()))).reset_index()
save(rss, "share_vs_slope_spearman_summary")
print("\nP1b: Spearman of the readouts against the share s and the slope share g over the active coordinates:\n",
      rss.round(3).to_string(index=False))
cls = sub.copy()
cls["cls"] = np.where(cls.family == "decoupled",
                      cls["rank"].map({0: "high-share smooth", 1: "high-share smooth", 2: "high-share rough", 3: "high-share rough",
                                       4: "low-share smooth", 5: "low-share smooth", 6: "low-share rough", 7: "low-share rough"}),
                      "rank " + (cls["rank"] + 1).astype(str))
br = cls.groupby(["family", "method", "cls"]).agg(
    n=("coord", "size"), s=("s", "first"), ell=("ell", "first"), g_median=("g", "median"), frac_detected=("detected", "mean"),
    frac_topS_native=("topS_native", "mean"), frac_topS_sobol=("topS_sobol", "mean"),
    median_native_rank=("native_rank", "median"), median_native=("native_median", "median"),
    median_sobol_hat=("sobol_hat", "median"), median_s_deflated=("s_deflated", "median")).reset_index()
save(br, "share_vs_slope_breakdown_by_class")
print("\nanti_aligned per rank (s 0.35 ... 0.03, ell 3.0 ... 0.06):\n",
      br[br.family == "anti_aligned"][["method", "cls", "frac_detected", "frac_topS_native", "median_native_rank",
                                       "median_native", "median_sobol_hat"]].round(3).to_string(index=False))

# ================================================================== 12. wins against sobol, and the ten-seed bounds
pw = pd.read_csv(SNAP / "tables" / "paired_wilcoxon_final_regret.csv", dtype={"seed": str})
vs = pw[(pw.reference == "sobol")]
save(vs.groupby(["prior_family", "cell"]).agg(families=("family", "size"),
                                              families_10_of_10=("n_cell_better", lambda x: int((x == 10).sum())),
                                              min_n_cell_better=("n_cell_better", "min"),
                                              families_p_gt_0_01=("p_value", lambda x: int((x > 0.01).sum()))).reset_index(),
     "wins_vs_sobol_summary")
rows = []
for k in range(5, 11):
    lo, hi = stats.binomtest(k, 10).proportion_ci(confidence_level=0.95, method="exact")
    rows.append(dict(wins_of_10=k, sign_test_two_sided_p=float(stats.binomtest(k, 10, 0.5).pvalue),
                     win_prob_ci95_low=float(lo), win_prob_ci95_high=float(hi)))
save(pd.DataFrame(rows), "ten_seed_bounds")
print("\nDONE")
