#!/usr/bin/env python
"""The narrative's own figures (figures/*.png), from tables/ only. Colours and line styles follow the snapshot's
analyze.py METHOD_TABLE (the dataviz reference palette in its fixed slot order), so a cell keeps its colour across
every figure: PL blue, AL orange, PA aqua, AA yellow; R2-D2 twins in their twin's colour with open markers or
dashed lines; sobol magenta, dsp_map green, oracle_S violet.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(sys.argv[1])
TAB, FIG = OUT / "tables", OUT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10,
    "legend.fontsize": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e5e1", "grid.linewidth": 0.6, "axes.edgecolor": "#6f6e6a", "xtick.color": "#1a1a1a",
    "ytick.color": "#1a1a1a", "axes.labelcolor": "#1a1a1a", "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "lines.linewidth": 1.8, "savefig.facecolor": "#fcfcfb",
})
INK, INK2, MUTED, SURF = "#0b0b0b", "#52514e", "#898781", "#fcfcfb"
HC = ["product-lengthscale", "additive-lengthscale", "product-amplitude", "additive-amplitude"]
R2 = [c + "_r2d2" for c in HC]
COLOR = {"product-lengthscale": "#2a78d6", "additive-lengthscale": "#eb6834", "product-amplitude": "#1baf7a",
         "additive-amplitude": "#eda100", "sobol": "#e87ba4", "dsp_map": "#008300", "oracle_S": "#4a3aa7"}
COLOR.update({c + "_r2d2": COLOR[c] for c in HC})
SHORT = {"product-lengthscale": "PL", "additive-lengthscale": "AL", "product-amplitude": "PA",
         "additive-amplitude": "AA", "sobol": "sobol", "dsp_map": "dsp_map", "oracle_S": "oracle_S"}
SHORT.update({c + "_r2d2": SHORT[c] + "-R2" for c in HC})
MARK = {"product-lengthscale": "o", "additive-lengthscale": "s", "product-amplitude": "^", "additive-amplitude": "D"}
FAMS = ["aligned3", "aligned10", "anti_aligned", "decoupled",
        "interaction_g0.00", "interaction_g0.25", "interaction_g0.50", "interaction_g0.75"]
FLAB = {"aligned3": "aligned3", "aligned10": "aligned10", "anti_aligned": "anti_aligned", "decoupled": "decoupled",
        "interaction_g0.00": "γ = 0", "interaction_g0.25": "γ = 0.25", "interaction_g0.50": "γ = 0.5",
        "interaction_g0.75": "γ = 0.75"}
GAM = ["interaction_g0.00", "interaction_g0.25", "interaction_g0.50", "interaction_g0.75"]
GV = [0.0, 0.25, 0.5, 0.75]
SESOI = 0.3
runs = pd.read_csv(TAB / "per_run_last_readout.csv", dtype={"seed": str})
W = runs.pivot_table(index=["family", "seed"], columns="method", values="y_199")
rng = np.random.default_rng(1)


def jitter(n, w=0.16):
    return rng.uniform(-w, w, n)


def endlabel(ax, x, y, text, dy=0.0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=8.5, color=INK2)


def spread_labels(ax, x, items, min_frac=0.055):
    """Right-end labels for (y, text) pairs, pushed apart to at least min_frac of the y-range and tied to their
    line ends with hairline leaders (never stacked on top of each other)."""
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_frac
    items = sorted(items)
    placed = []
    for y, t in items:
        yy = y if not placed or y - placed[-1][0] >= gap else placed[-1][0] + gap
        placed.append((yy, t, y))
    over = placed[-1][0] - (hi - gap / 2)
    if over > 0:
        placed = [(yy - over, t, y) for yy, t, y in placed]
    xt = x + 0.035 * (ax.get_xlim()[1] - ax.get_xlim()[0])
    for yy, t, y in placed:
        ax.annotate(t, (x, y), xytext=(xt, yy), textcoords="data", va="center", fontsize=8.5, color=INK2,
                    arrowprops=dict(arrowstyle="-", color="#c3c2b7", lw=0.8, shrinkA=0, shrinkB=2))


# ------------------------------------------------------------------ 1. structure and parameterization contrasts within a cell
CON = [("AL − PL", "additive-lengthscale", "product-lengthscale", "structure, lengthscale column"),
       ("AA − PA", "additive-amplitude", "product-amplitude", "structure, amplitude column"),
       ("AA − AL", "additive-amplitude", "additive-lengthscale", "parameterization, additive row"),
       ("PA − PL", "product-amplitude", "product-lengthscale", "parameterization, product row")]
fig, axes = plt.subplots(1, 4, figsize=(13.5, 4.6), sharey=True)
for ax, (lab, a, b, what) in zip(axes, CON):
    d = (W[a] - W[b]).unstack("seed").loc[FAMS]
    ax.axhspan(-SESOI, SESOI, color="#f0efec", zorder=0, lw=0)
    ax.axhline(0, color=MUTED, lw=1, zorder=1)
    for k, f in enumerate(FAMS):
        v = d.loc[f].values
        ax.scatter(k + jitter(len(v)), v, s=22, color=COLOR[a], edgecolor=SURF, linewidth=0.8, zorder=3,
                   marker=MARK[a])
        ax.plot([k - 0.3, k + 0.3], [np.median(v)] * 2, color=INK, lw=2, zorder=4, solid_capstyle="round")
    ax.set_xticks(range(len(FAMS)), [FLAB[f] for f in FAMS], rotation=40, ha="right")
    ax.set_title(f"{lab}\n({what})")
    ax.axvline(3.5, color="#c3c2b7", lw=0.8)
axes[0].set_ylabel("difference in log10 final regret (t = 199)\nnegative = first-named cell better")
fig.suptitle("Half-Cauchy cells: each structure and parameterization contrast within a column or row of the 2×2, "
             "per seed (dots) and median (bar); grey band = ±0.3, the preregistered smallest effect", fontsize=10.5)
fig.tight_layout()
fig.savefig(FIG / "contrasts_by_family.png", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ 2. the interaction sweep
sw = pd.read_csv(TAB / "interaction_sweep_contrasts.csv")
fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), sharex=True)
for col, (pf, cells, ls, mfc) in enumerate([("half-Cauchy", HC, "-", None), ("R2-D2", R2, "--", SURF)]):
    ax = axes[0, col]
    ends = []
    for m in cells + ["oracle_S", "dsp_map", "sobol"]:
        med = [float(np.median(W.loc[f][m].values)) for f in GAM]
        style = {"oracle_S": "-.", "dsp_map": (0, (5, 2)), "sobol": ":"}.get(m, ls)
        base = m.replace("_r2d2", "")
        ax.plot(GV, med, ls=style, color=COLOR[m], lw=1.8 if m in cells else 1.4,
                marker=MARK.get(base, None), ms=6, mfc=(mfc if m in cells and mfc else COLOR[m]),
                mec=COLOR[m] if m in cells else SURF, mew=1.2, zorder=3)
        ends.append((med[-1], SHORT[m]))
    ax.set_title(f"{pf} cells: median log10 final regret over 10 seeds")
    ax.set_ylabel("median log10 regret (t = 199)")
    ax.set_xlim(-0.05, 0.92)
    spread_labels(ax, GV[-1], ends)
    ax = axes[1, col]
    pfk = "HC" if col == 0 else "R2D2"
    ax.axhspan(-SESOI, SESOI, color="#f0efec", zorder=0, lw=0)
    ax.axhline(0, color=MUTED, lw=1)
    for con, base, lab in [("S_len", "additive-lengthscale", "AL − PL"), ("S_amp", "additive-amplitude", "AA − PA")]:
        r = sw[(sw.prior_family == pfk) & (sw.contrast == con)].sort_values("gamma")
        ax.fill_between(r.gamma, r.lo90, r.hi90, color=COLOR[base], alpha=0.12, lw=0)
        ax.plot(r.gamma, r["median"], color=COLOR[base], ls=ls, marker=MARK[base], ms=6,
                mfc=(SURF if col else COLOR[base]), mec=COLOR[base], mew=1.2, zorder=3)
        endlabel(ax, 0.75, float(r["median"].iloc[-1]), lab)
    ax.set_title(f"{pf}: additive minus product within a column\n(median over seeds, band = 90 % seed bootstrap)")
    ax.set_ylabel("difference in log10 regret\nnegative = additive cell better")
    ax.set_xlabel("interaction share γ of the objective's variance")
    ax.set_xticks(GV)
    ax.set_xlim(-0.05, 0.9)
fig.tight_layout()
fig.savefig(FIG / "interaction_sweep.png", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ 3. the prior-family twin difference by family
d199 = pd.read_csv(TAB / "twin_delta_t199_per_unit.csv", dtype={"seed": str})
fig, axes = plt.subplots(1, 4, figsize=(13.5, 4.4), sharey=True)
for ax, c in zip(axes, R2):
    base = c.replace("_r2d2", "")
    g = d199[d199.cell == c]
    ax.axhline(0, color=MUTED, lw=1)
    ax.axhline(SESOI, color="#c3c2b7", lw=1)
    for k, f in enumerate(FAMS):
        v = g[g.family == f].delta.values
        ax.scatter(k + jitter(len(v)), v, s=24, facecolor=SURF, edgecolor=COLOR[base], linewidth=1.3,
                   marker=MARK[base], zorder=3)
        ax.plot([k - 0.3, k + 0.3], [np.median(v)] * 2, color=INK, lw=2, zorder=4, solid_capstyle="round")
    ax.set_xticks(range(len(FAMS)), [FLAB[f] for f in FAMS], rotation=40, ha="right")
    ax.set_title(f"{SHORT[c]} − {SHORT[base]}: pooled median {np.median(g.delta):+.2f}")
    ax.axvline(3.5, color="#c3c2b7", lw=0.8)
axes[0].set_ylabel("Δ = log10 regret(R2-D2) − log10 regret(half-Cauchy twin)\npositive = R2-D2 worse")
fig.suptitle("The prior family at t = 199: each R2-D2 cell against its half-Cauchy twin, per seed (open markers) "
             "and median (bar); grey line = +0.3", fontsize=10.5)
fig.tight_layout()
fig.savefig(FIG / "twin_delta_by_family.png", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ 4. when the gap opens
dt = pd.read_csv(TAB / "twin_delta_over_t_pooled.csv")
fig, ax = plt.subplots(figsize=(7.6, 4.4))
ax.axhline(0, color=MUTED, lw=1)
ax.axhline(SESOI, color="#c3c2b7", lw=1)
ends = []
for c in R2:
    base = c.replace("_r2d2", "")
    r = dt[dt.cell == c].sort_values("t")
    ax.fill_between(r.t, r.lo90_median, r.hi90_median, color=COLOR[base], alpha=0.10, lw=0)
    ax.plot(r.t, r["median"], color=COLOR[base], marker=MARK[base], ms=5.5, mec=SURF, mew=1)
    ends.append((float(r["median"].iloc[-1]), f"{SHORT[c]} − {SHORT[base]}"))
for k, (y, lab) in enumerate(sorted(ends)):
    ax.annotate(lab, (199, y), xytext=(8, (k - 1.5) * 9), textcoords="offset points", va="center", fontsize=8.5,
                color=INK2, arrowprops=dict(arrowstyle="-", color="#c3c2b7", lw=0.8))
ax.set_xlim(15, 235)
ax.set_xlabel("iteration t")
ax.set_ylabel("median Δ over the 80 (family, seed) units\n(log10 regret, R2-D2 minus twin)")
ax.set_title("When the R2-D2 deficit opens (band = 90 % bootstrap of the median over units; grey line = +0.3)")
fig.tight_layout()
fig.savefig(FIG / "twin_delta_over_t.png", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ 5. what the R2-D2 prior does to the posterior (t = 199)
per = pd.read_csv(TAB / "draws_structure_per_fit.csv", dtype={"seed": str})
per = per[per.t == 199]
prior = pd.read_csv(TAB / "r2d2_prior_allocation_on_S.csv")
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
for ax, col, lab in [(axes[0], "f_S", "posterior allocation on the true set S\n(median over the 16 retained draws)"),
                     (axes[1], "n_active_draw", "coordinates counted active per draw\n(median over draws; log scale)")]:
    xt = []
    for k, cell in enumerate(HC):
        for j, (pf, filled) in enumerate([("HC", True), ("R2D2", False)]):
            x = 2.6 * k + j
            v = per[(per.cell == cell) & (per.prior_family == pf)][col].values
            ax.scatter(x + jitter(len(v), 0.22), v, s=14, marker=MARK[cell], facecolor=COLOR[cell] if filled else SURF,
                       edgecolor=COLOR[cell] if not filled else SURF, linewidth=1.0 if not filled else 0.6, zorder=3)
            ax.plot([x - 0.32, x + 0.32], [np.median(v)] * 2, color=INK, lw=2, zorder=4, solid_capstyle="round")
            xt.append((x, f"{SHORT[cell]}{'' if filled else '-R2'}"))
    ax.set_xticks([x for x, _ in xt], [t for _, t in xt])
    ax.set_ylabel(lab)
if True:
    lo, hi = float(prior.prior_q05.min()), float(prior.prior_q95.max())
    axes[0].axhspan(lo, hi, color="#f0efec", zorder=0, lw=0)

    axes[0].set_ylim(-0.03, 1.05)
    axes[1].set_yscale("log")
    axes[1].axhspan(3, 10, color="#f0efec", zorder=0, lw=0)

axes[0].set_title("Where the posterior puts its relevance (80 fits per bar; filled = half-Cauchy,\nopen = R2-D2); "
                  "grey band = the R2-D2 prior's 5–95 % for |S| = 3 to 10 coordinates")
axes[1].set_title("How many coordinates the native rule calls active\n(grey band = the true |S|, 3 to 10)")
fig.tight_layout()
fig.savefig(FIG / "r2d2_posterior_allocation.png", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ 6. share against slope share on anti_aligned (brief P1b)
co = pd.read_csv(TAB / "per_coordinate_last_readout.csv", dtype={"seed": str})
aa = co[co.family == "anti_aligned"].copy()
aa["pos_native"] = aa.groupby(["method", "seed"]).native_median.rank(ascending=False, method="average")
aa["pos_sobol"] = aa.groupby(["method", "seed"]).sobol_hat.rank(ascending=False, method="average")
fig, axes = plt.subplots(1, 4, figsize=(13.5, 4.0), sharey=True)
ranks = np.arange(1, 7)
for ax, cell in zip(axes, HC):
    ax.plot(ranks, ranks, color="#c3c2b7", lw=1, zorder=1)
    ax.plot(ranks, ranks[::-1], color="#c3c2b7", lw=1, ls=(0, (2, 2)), zorder=1)
    for m, filled, ls in [(cell, True, "-"), (cell + "_r2d2", False, "--")]:
        g = aa[aa.method == m].groupby("rank").pos_native.median().reindex(range(6)).values
        ax.plot(ranks, g, color=COLOR[cell], ls=ls, marker=MARK[cell], ms=6, mfc=COLOR[cell] if filled else SURF,
                mec=COLOR[cell], mew=1.2, zorder=3, label=f"{SHORT[m]}, native score")
    gs = aa[aa.method == cell].groupby("rank").pos_sobol.median().reindex(range(6)).values
    ax.plot(ranks, gs, color=INK2, lw=1.4, marker="x", ms=5, zorder=2, label=f"{SHORT[cell]}, sobol_hat")
    ax.set_xticks(ranks, ["1\n.35/3.0", "2\n.25/.50", "3\n.18/.27", "4\n.12/.18", "5\n.07/.11", "6\n.03/.06"])
    ax.set_title(SHORT[cell])
axes[0].invert_yaxis()
from matplotlib.lines import Line2D  # noqa: E402
fig.legend(handles=[Line2D([], [], color=INK2, marker="o", ms=6, label="half-Cauchy cell, native score (cell colour)"),
                    Line2D([], [], color=INK2, ls="--", marker="o", ms=6, mfc=SURF, label="its R2-D2 twin, native score"),
                    Line2D([], [], color=INK2, lw=1.4, marker="x", ms=5, label="half-Cauchy cell, sobol_hat")],
           loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.07), fontsize=8.5)
axes[0].set_ylabel("median position among the six active coordinates\n(1 = scored most active)")
for ax in axes:
    ax.set_xlabel("coordinate rank: share s / lengthscale ell")
fig.suptitle("anti_aligned: which coordinate each readout puts first. Solid grey diagonal = ordering by share; "
             "dashed grey = by slope (roughness)", fontsize=10.5)
fig.tight_layout()
fig.savefig(FIG / "share_vs_slope_anti_aligned.png", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ 7. identification by prior family (PR4)
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
for ax, col, lab in [(axes[0], "ap_native", "AP, ranking by the cell's native score"),
                     (axes[1], "ap_sobol", "AP, ranking by sobol_hat")]:
    xt = []
    for k, cell in enumerate(HC):
        for j, (m, filled) in enumerate([(cell, True), (cell + "_r2d2", False)]):
            x = 2.6 * k + j
            v = runs[runs.method == m][col].values
            ax.scatter(x + jitter(len(v), 0.22), v, s=14, marker=MARK[cell], facecolor=COLOR[cell] if filled else SURF,
                       edgecolor=COLOR[cell] if not filled else SURF, linewidth=1.0 if not filled else 0.6, zorder=3)
            ax.plot([x - 0.32, x + 0.32], [np.median(v)] * 2, color=INK, lw=2, zorder=4, solid_capstyle="round")
            xt.append((x, SHORT[m]))
    ax.set_xticks([x for x, _ in xt], [t for _, t in xt])
    ax.set_title(lab + " (80 runs per bar, t = 199)")
axes[0].set_ylabel("average precision of the true active set")
fig.tight_layout()
fig.savefig(FIG / "identification_by_prior.png", bbox_inches="tight")
plt.close(fig)
print("figures:", sorted(p.name for p in FIG.glob("*.png")))
