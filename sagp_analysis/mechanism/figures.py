#!/usr/bin/env python
"""Every figure of the exploratory mechanism analyses, from the tables alone.

    python figures.py <out>

reads `<out>/tables/`, which `tier_a.py merge`, `acq_tables.py`, `kernel_dim.py merge` and `ell_profile.py`
write, and writes `<out>/figures/<name>.png` and `.pdf`. It needs pandas and matplotlib, and no run and no model code. Each
function of `FIGURES` draws one figure from the tables directory into the output directory. One whose
table is absent or empty, or holds no row it could show, raises `Skip`. `main` prints a line for it, and
one with "FAILED" for any other error in a figure, goes on to the next and still exits 0, so its output
has to be read. The files of an earlier call are removed first, so a figure that is there was drawn from the
tables beside it.

The colors, markers, labels and rcParams are those of
`sagp_analysis/narrative/2026-10-05-1053/figures.py`, so a method keeps its color across the thesis.
Lines are medians over seeds and bands their 95 % bootstrap intervals, as the tables hold them.
"""
from __future__ import annotations

import sys
from collections.abc import Callable, Iterable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import common  # noqa: E402

STYLE = {
    "figure.dpi": 130, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10,
    "legend.fontsize": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e5e1", "grid.linewidth": 0.6, "axes.edgecolor": "#6f6e6a", "xtick.color": "#1a1a1a",
    "ytick.color": "#1a1a1a", "axes.labelcolor": "#1a1a1a", "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "lines.linewidth": 1.8,
    "savefig.facecolor": "#fcfcfb",
}
MUTED = "#898781"
COLOR = {"product-lengthscale": "#2a78d6", "additive-lengthscale": "#eb6834", "product-amplitude": "#1baf7a",
         "additive-amplitude": "#eda100", "sobol": "#e87ba4", "dsp_map": "#008300", "oracle_S": "#4a3aa7"}
SHORT = {"product-lengthscale": "PL", "additive-lengthscale": "AL", "product-amplitude": "PA",
         "additive-amplitude": "AA", "sobol": "sobol", "dsp_map": "dsp_map", "oracle_S": "oracle_S"}
MARK = {"product-lengthscale": "o", "additive-lengthscale": "s", "product-amplitude": "^", "additive-amplitude": "D"}
FLAB = {"aligned3": "aligned3", "aligned10": "aligned10", "anti_aligned": "anti_aligned", "decoupled": "decoupled",
        "interaction_g0.00": "γ = 0", "interaction_g0.25": "γ = 0.25", "interaction_g0.50": "γ = 0.5",
        "interaction_g0.75": "γ = 0.75"}
METHODS = tuple(COLOR)
CELLS = METHODS[:4]
AMPLITUDE = ("product-amplitude", "additive-amplitude")
LENGTHSCALE = ("product-lengthscale", "additive-lengthscale")
KINDS = {"share_equal_interior": ("same value as the parent, in the interior", "#52514e"),
         "share_equal_bound": ("at the same bound as the parent", "#d8a19c"),
         "share_near": ("within 0.005 of the parent", "#b0aea6"),
         "share_new_bound": ("moved onto 0 or 1", "#b3261e"),
         "share_other": ("any other value", "#e3e1da")}
POOL = {"sobol": ("Sobol point", "#e3e1da"),
        "perturb_all": ("a best point, every coordinate perturbed", "#b0aea6"),
        "raasp": ("a best point, a random subset perturbed", "#52514e")}
ITERATION = "BO iteration t"
SEEDS = "lines: median over seeds; bands: 95 % bootstrap interval over seeds"
DRAWS = "draws the loop used, not a posterior; many NUTS fits failed the convergence check"
REPLAY = "replays of the acquisition optimizer: one draw of its randomness on the draws the loop used"


class Skip(Exception):
    """The tables hold nothing for this figure; the message says what is missing."""


# --- helpers ---


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise Skip(f"{path.name} is absent")
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        raise Skip(f"{path.name} is empty") from None


def load(tables: Path, name: str, scopes: Iterable[str] = common.FAMILIES) -> pd.DataFrame:
    """The rows of a table on `scopes`, by default the synthetic families."""
    path = Path(tables) / f"{name}.csv"
    table = _read(path)
    table = table[table.family.isin(tuple(scopes))]
    if table.empty:
        raise Skip(f"{path.name} has no rows on {', '.join(scopes)}")
    return table


def panels(table: pd.DataFrame, scopes: Iterable[str], rows: Iterable[str], sharey="row"):
    """A grid with one column per scope the table holds and one labeled row per entry of `rows`."""
    scopes, rows = [scope for scope in scopes if (table.family == scope).any()], list(rows)
    fig, axes = plt.subplots(
        len(rows), len(scopes), sharex=True, sharey=sharey, squeeze=False, layout="constrained",
        figsize=(max(8.0, 2.0 * len(scopes) + 1.2), 2.1 * len(rows) + 1.5))
    for ax, scope in zip(axes[0], scopes):
        ax.set_title(FLAB.get(scope, scope))
    for ax, label in zip(axes[:, 0], rows):
        ax.set_ylabel(label)
    return fig, axes, scopes


def draw(ax, rows: pd.DataFrame, method: str, style: str = "-", band: bool = True,
         width: float = 1.4) -> None:
    """The median of one method against t, and the interval over seeds."""
    rows = rows[rows.method == method].sort_values("t")
    if rows.empty:
        return
    if band:
        ax.fill_between(rows.t, rows.low, rows.high, color=COLOR[method], alpha=0.12, lw=0)
    ax.plot(rows.t, rows["median"], color=COLOR[method], ls=style, lw=width)


def method_keys(rows: pd.DataFrame, methods: Iterable[str] = METHODS) -> list[Line2D]:
    present = set(rows.method)
    return [Line2D([], [], color=COLOR[m], label=SHORT[m]) for m in methods if m in present]


def style_key(style: str, label: str) -> Line2D:
    return Line2D([], [], color=MUTED, ls=style, label=label)


def finish(fig, axes, out: Path, name: str, title: str, keys: list,
           xlabel: str | None = ITERATION) -> None:
    """Label the lowest panels unless `xlabel` is None, add title and legend, and save the figure."""
    if xlabel is not None:
        for ax in axes[-1]:
            ax.set_xlabel(xlabel)
    fig.suptitle(f"Exploratory. {title}", fontsize=10.5)
    fig.legend(handles=keys, loc="outside lower center", ncols=min(len(keys), 9), frameon=False)
    Path(out).mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(Path(out) / f"{name}.{suffix}")
    plt.close(fig)


# --- boundary ---


def _boundary(tables: Path, out: Path, name: str, scopes, groups: dict[str, str], title: str) -> None:
    table = load(tables, "boundary_by_t", scopes)
    table = table[(table.band == 0) & table.group.isin(groups)]
    if table.empty:
        raise Skip(f"boundary_by_t.csv has none of the groups {', '.join(groups)}")
    fig, axes, scopes = panels(table, scopes, groups.values(), sharey=True)
    for i, group in enumerate(groups):
        for ax, scope in zip(axes[i], scopes):
            rows = table[(table.family == scope) & (table.group == group)]
            for method in METHODS:
                draw(ax, rows[rows.quantity == "share"], method, width=1.0)
                if group == "active_opt_bound":
                    draw(ax, rows[rows.quantity == "share_correct_end"], method, ":", band=False,
                         width=0.9)
            ax.set_ylim(-0.03, 1.03)
    keys = method_keys(table)
    if "active_opt_bound" in groups:
        keys.append(style_key(":", "at the end where the optimum is"))
    finish(fig, axes, out, name, title, keys)


def boundary_by_iteration(tables: Path, out: Path) -> None:
    _boundary(tables, out, "boundary_by_iteration", common.FAMILIES,
              {"active_opt_interior": "active,\noptimum in the interior",
               "active_opt_bound": "active,\noptimum at a bound", "inactive": "inactive"},
              f"Share of a query's coordinates at exactly 0 or 1, by group\n{SEEDS}")


def boundary_bencher(tables: Path, out: Path) -> None:
    _boundary(tables, out, "boundary_bencher", common.BENCH_TASKS,
              {"all": "all coordinates", "dominant": "dominant", "secondary": "secondary"},
              "Share of a query's coordinates at exactly 0 or 1, Bencher tasks\nThe dominant/secondary "
              f"split is itself defined by the border: read it beside the first row\n{SEEDS}")


def inheritance(tables: Path, out: Path) -> None:
    table = load(tables, "inheritance_by_bin")
    table = table[(table.group == "inactive") & table.quantity.isin(KINDS)]
    if table.empty:
        raise Skip("inheritance_by_bin.csv has no inactive group")
    if missing := set(KINDS) - set(table.quantity):  # as in the tables of an earlier version
        raise Skip(f"inheritance_by_bin.csv has no {' or '.join(sorted(missing))}")
    bins = sorted(table.t_bin.unique(), key=lambda t_bin: int(t_bin.split("-")[0]))
    methods = [method for method in METHODS if (table.method == method).any()]
    fig, axes, scopes = panels(table, common.FAMILIES, [f"t = {b}\nshare" for b in bins], sharey=True)
    for i, t_bin in enumerate(bins):
        for ax, scope in zip(axes[i], scopes):
            rows = table[(table.family == scope) & (table.t_bin == t_bin)]
            shares = rows.pivot(index="method", columns="quantity", values="median")
            shares = shares.reindex(index=methods, columns=list(KINDS)).fillna(0.0)  # no bar if absent
            bottom = 0.0
            for kind, (_, color) in KINDS.items():
                ax.bar(range(len(methods)), shares[kind], bottom=bottom, color=color, width=0.75)
                bottom = bottom + shares[kind]
            ax.set_xticks(range(len(methods)), [SHORT[m] for m in methods], rotation=90)
            ax.grid(axis="x", visible=False)
            ax.set_axisbelow(True)
    finish(fig, axes, out, "inheritance",
           "Inactive coordinates of a query against the earlier point it shares most values with, its parent:\n"
           "equal to the parent's in the interior, equal at the same bound, near, moved onto a bound, other. Only "
           "the first is evidence of inheritance:\n"
           "queries pushed to the bounds independently agree there by chance\n"
           "bars: medians over seeds of each share, so a stack need not sum to exactly 1",
           [Patch(color=color, label=label) for label, color in KINDS.values()], xlabel=None)


# --- exploration ---


def _otsd(tables: Path, out: Path, name: str, scopes, spaces: dict[str, str], where: str) -> None:
    table = load(tables, "otsd_by_t", scopes)
    table = table[(table.quantity == "ratio_to_sobol") & table.space.isin(spaces)
                  & (table.method != "sobol")]
    if table.empty:
        raise Skip("otsd_by_t.csv has no ratio to the sobol runs")
    fig, axes, scopes = panels(table, scopes, spaces.values())
    for i, space in enumerate(spaces):
        for ax, scope in zip(axes[i], scopes):
            ax.axhline(1.0, color=MUTED, lw=1)
            for method in METHODS:
                draw(ax, table[(table.family == scope) & (table.space == space)], method)
    finish(fig, axes, out, name,
           f"Observation traveling salesman distance over that of random search, {where}\n"
           f"below 1: less exploration than random search; {SEEDS}", method_keys(table))


def otsd_ratio(tables: Path, out: Path) -> None:
    _otsd(tables, out, "otsd_ratio", common.FAMILIES,
          {"full": "ratio,\nall coordinates", "active": "ratio,\nactive", "inactive": "ratio,\ninactive"},
          "synthetic families")


def otsd_bencher(tables: Path, out: Path) -> None:
    _otsd(tables, out, "otsd_bencher", common.BENCH_TASKS,
          {"full": "ratio,\nall coordinates", "dominant": "ratio,\ndominant",
           "secondary": "ratio,\nsecondary"}, "Bencher tasks")


# --- the sampler ---


def sampler_by_iteration(tables: Path, out: Path) -> None:
    table = load(tables, "sampler_by_bin")
    table["t"] = [sum(map(int, t_bin.split("-"))) / 2 for t_bin in table.t_bin]
    labels = {"r_hat_max": "largest R-hat", "n_eff_min": "smallest effective\nsample size",
              "saturated": "share of transitions\nat the tree-depth cap",
              "share_excluded": "share of fits\nexcluded"}
    fig, axes, scopes = panels(table, common.FAMILIES, labels.values())
    for i, quantity in enumerate(labels):
        for ax, scope in zip(axes[i], scopes):
            rows = table[table.family == scope]
            for method in CELLS:
                if quantity == "saturated":
                    bounds = rows[rows.method == method].pivot(index="t", columns="quantity",
                                                               values="median")
                    if {"sat_lo", "sat_hi"} <= set(bounds):
                        ax.fill_between(bounds.index, bounds.sat_lo, bounds.sat_hi, alpha=0.25, lw=1,
                                        color=COLOR[method])
                else:
                    draw(ax, rows[rows.quantity == quantity], method)
            if quantity in ("saturated", "share_excluded"):
                ax.set_ylim(-0.03, 1.03)
    finish(fig, axes, out, "sampler_by_iteration",
           f"State of the NUTS chains of the four cells, per 20 iterations\n{SEEDS}; third row: from the "
           "least to the greatest share the stored step counts allow", method_keys(table, CELLS))


# --- hyperparameters ---


def _trajectories(tables: Path, out: Path, name: str, scopes, on: str, off: str) -> None:
    table = load(tables, "trajectory_by_t", scopes)
    table = table[(table.quantity == "median") & table.group.isin((on, off))]
    if table.empty:
        raise Skip(f"trajectory_by_t.csv has neither {on} nor {off}")
    # The amplitude cells store their lengthscale as `kernel_ell`, all other models as `lengthscale`.
    others = tuple(method for method in METHODS if method not in AMPLITUDE)
    lines = {"squared amplitude\n(log10)": [("a_sq", AMPLITUDE)],
             "inverse squared\nlengthscale (log10)": [("kernel_inv_length_sq", LENGTHSCALE)],
             "lengthscale\n(log10)": [("kernel_ell", AMPLITUDE), ("lengthscale", others)]}
    fig, axes, scopes = panels(table, scopes, lines)
    for i, sites in enumerate(lines.values()):
        for ax, scope in zip(axes[i], scopes):
            for site, methods in sites:
                rows = table[(table.family == scope) & (table.site == site)]
                for method in methods:
                    draw(ax, rows[rows.group == on], method)
                    draw(ax, rows[rows.group == off], method, "--")
    finish(fig, axes, out, name,
           f"Relevance and lengthscale over the iterations, median over a group's coordinates\n{DRAWS}\n"
           f"{SEEDS}", [*method_keys(table), style_key("-", on), style_key("--", off)])


def hyper_trajectories(tables: Path, out: Path) -> None:
    _trajectories(tables, out, "hyper_trajectories", common.FAMILIES, "active", "inactive")


def hyper_trajectories_bencher(tables: Path, out: Path) -> None:
    _trajectories(tables, out, "hyper_trajectories_bencher", common.BENCH_TASKS, "dominant", "secondary")


def contraction(tables: Path, out: Path) -> None:
    table = load(tables, "contraction_by_t")
    table = table[(table.quantity == "contraction") & table.group.isin(("active", "inactive"))]
    if table.empty:
        raise Skip("contraction_by_t.csv has neither active nor inactive")
    lines = {"contraction of the\nlengthscale": ("kernel_ell",),
             "contraction of the\nlocal scale": ("_a_sq", "_kernel_inv_length_sq")}
    fig, axes, scopes = panels(table, common.FAMILIES, lines)
    for i, sites in enumerate(lines.values()):
        for ax, scope in zip(axes[i], scopes):
            ax.axhline(0.0, color=MUTED, lw=1)
            rows = table[(table.family == scope) & table.site.isin(sites)]
            for method in CELLS:
                draw(ax, rows[rows.group == "active"], method)
                draw(ax, rows[rows.group == "inactive"], method, "--")
    finish(fig, axes, out, "contraction",
           "Contraction of the draws against the prior: 0 = as wide as the prior, 1 = a point\n"
           f"{DRAWS}\n{SEEDS}",
           [*method_keys(table, CELLS), style_key("-", "active"), style_key("--", "inactive")])


# --- complexity ---


def _oracle_gaps(tables: Path, last: int) -> pd.DataFrame | None:
    """The gaps to `oracle_S` at `last`; None without the table or without `oracle_S` runs."""
    path = Path(tables) / "size_contrast.csv"
    if not path.exists():
        return None
    table = _read(path)
    table = table[(table.kind == "oracle_gap") & (table.t == last)]
    return None if table.empty else table  # without any gap, the file has no column `family`


def regret_vs_size(tables: Path, out: Path) -> None:
    regret = load(tables, "regret")
    last = regret.t.max()
    regret = regret[regret.t == last]
    gaps = _oracle_gaps(tables, last)
    fig, axes = plt.subplots(1, 1 if gaps is None else 2, figsize=(5 if gaps is None else 12, 5),
                             layout="constrained", squeeze=False,
                             width_ratios=None if gaps is None else (1, 2))
    methods = [method for method in METHODS if (regret.method == method).any()]
    shifts = {method: 0.11 * (k - (len(methods) - 1) / 2) for k, method in enumerate(methods)}
    ax = axes[0, 0]
    for method in methods:
        points = []
        for size, family in ((3, "aligned3"), (10, "aligned10")):
            z = regret[(regret.method == method) & (regret.family == family)].z
            if len(z):
                points.append((size + shifts[method], *common.seed_interval(z.to_numpy())))
        _intervals(ax, points, method, line=True)
    ax.set(xticks=(3, 10), xlim=(1.5, 11.5), xlabel="number of active coordinates |S|",
           ylabel=f"log10 regret at t = {last}", title="aligned3 and aligned10")
    if gaps is not None:
        ax = axes[0, 1]
        families = [family for family in common.FAMILIES if (gaps.family == family).any()]
        for method in methods:
            rows = gaps[gaps.method == method]
            _intervals(ax, [(families.index(row.family) + shifts[method], row["median"], row.low, row.high)
                            for _, row in rows.iterrows()], method)
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xticks(range(len(families)), [FLAB[f] for f in families], rotation=30, ha="right")
        ax.set(ylabel="log10 regret minus that of oracle_S", title="gap to oracle_S, paired over seeds")
    finish(fig, axes, out, "regret_vs_size",
           "Regret and the number of active coordinates\n"
           "points: median over seeds; bars: 95 % bootstrap interval over seeds",
           [Line2D([], [], color=COLOR[m], marker=MARK.get(m, "x"), label=SHORT[m]) for m in methods],
           xlabel=None)


def _intervals(ax, points: list[tuple[float, float, float, float]], method: str, line=False) -> None:
    """Points (x, median, low, high) with their intervals, joined if `line`."""
    if not points:
        return
    x, median, low, high = zip(*points)
    ax.vlines(x, low, high, color=COLOR[method], lw=1.4)
    ax.plot(x, median, color=COLOR[method], marker=MARK.get(method, "x"), ms=5.5, lw=1.0,
            ls="-" if line else "")


def infogain_ratio(tables: Path, out: Path) -> None:
    table = load(tables, "infogain_by_t")
    table = table[table.quantity == "ratio"]
    if table.empty:
        raise Skip("infogain_by_t.csv has no ratio")
    fig, axes, scopes = panels(table, common.FAMILIES, ["information gain\nover its ceiling"])
    for ax, scope in zip(axes[0], scopes):
        ax.axhline(1.0, color=MUTED, lw=1)
        for method in METHODS:
            draw(ax, table[table.family == scope], method)
        ax.set_ylim(0, 1.04)
    finish(fig, axes, out, "infogain_ratio",
           f"Information gain of the kernel matrix over its ceiling: 1 = a diagonal matrix\n{DRAWS}\n"
           f"{SEEDS}", method_keys(table))


# --- the acquisition replays ---


def _replay_rows(tables: Path, quantities: Iterable[str], over_t: bool) -> pd.DataFrame:
    """The rows of `acq_by_group` for `quantities`: a run's mean over t if `over_t`, else those per t."""
    table = load(tables, "acq_by_group")
    table = table[table.quantity.isin(tuple(quantities)) & ((table.t.astype(str) == "all") == over_t)]
    if table.empty:
        raise Skip(f"acq_by_group.csv has no {' or '.join(quantities)}")
    return table if over_t else table.assign(t=table.t.astype(int))


def _method_axis(ax, methods: list[str]) -> None:
    ax.set_xticks(range(len(methods)), [SHORT[m] for m in methods], rotation=90)
    ax.set_xlim(-0.6, len(methods) - 0.4)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)


def displacement_by_group(tables: Path, out: Path) -> None:
    table = _replay_rows(tables, ("share_moved", "share_moved_to_bound"), over_t=True)
    methods = [method for method in METHODS if (table.method == method).any()]
    groups = {"active": "active:\nshare moved", "inactive": "inactive:\nshare moved"}
    fig, axes, scopes = panels(table, common.FAMILIES, groups.values(), sharey=True)
    for i, group in enumerate(groups):
        for ax, scope in zip(axes[i], scopes):
            rows = table[(table.family == scope) & (table.group == group)]
            moved, to_bound = (rows[rows.quantity == quantity].set_index("method").reindex(methods)
                               for quantity in ("share_moved", "share_moved_to_bound"))
            ax.bar(range(len(methods)), moved["median"], color=[COLOR[m] for m in methods], width=0.7,
                   alpha=0.75)
            ax.vlines(range(len(methods)), moved.low, moved.high, color="#1a1a1a", lw=1.0)
            ax.plot(range(len(methods)), to_bound["median"], "x", color="#1a1a1a", ms=5)
            _method_axis(ax, methods)
            ax.set_ylim(-0.03, 1.03)
    finish(fig, axes, out, "displacement_by_group",
           "Share of a group's coordinates that L-BFGS-B moved by more than 1e-6 from the start\n"
           f"{REPLAY}\nmean over a run's replayed t; bars: median over seeds; lines: 95 % bootstrap "
           "interval over seeds",
           [*(Patch(color=COLOR[m], alpha=0.75, label=SHORT[m]) for m in methods),
            Line2D([], [], color="#1a1a1a", marker="x", ls="", label="moved onto 0 or 1")], xlabel=None)


def pool_provenance(tables: Path, out: Path) -> None:
    table = load(tables, "acq_per_replay")
    methods = [method for method in METHODS if (table.method == method).any()]
    ts = sorted(table.t.unique())
    fig, axes = plt.subplots(2, len(ts), sharex=True, sharey=True, squeeze=False, layout="constrained",
                             figsize=(max(8.0, 2.4 * len(ts)), 5.7))
    winners = {kind: (table.winner_kind == kind).astype(float) for kind in POOL}
    starts = {kind: table[f"start_{kind}"] for kind in POOL}
    for row, label, shares in zip(axes, ("share of the starts", "share of the winners"), (starts, winners)):
        row[0].set_ylabel(label)
        for ax, t in zip(row, ts):
            bottom = 0.0
            for kind, (_, color) in POOL.items():
                share = shares[kind][table.t == t].groupby(table.method).mean().reindex(methods).fillna(0.0)
                ax.bar(range(len(methods)), share, bottom=bottom, color=color, width=0.75)
                bottom = bottom + share.to_numpy()
            _method_axis(ax, methods)
    for ax, t in zip(axes[0], ts):
        ax.set_title(f"t = {t}")
    finish(fig, axes, out, "pool_provenance",
           "Part of the candidate pool that the five starts and the winning restart came from\n"
           f"{REPLAY}\nbars: share among the replays of all families and seeds, a description without "
           "an interval",
           [Patch(color=color, label=label) for label, color in POOL.values()], xlabel=None)


def lbfgs_iterations(tables: Path, out: Path) -> None:
    table = _replay_rows(tables, ("nit_mean",), over_t=False)
    fig, axes, scopes = panels(table, common.FAMILIES, ["L-BFGS-B iterations\nper restart"])
    for ax, scope in zip(axes[0], scopes):
        for method in METHODS:
            draw(ax, table[table.family == scope], method)
    finish(fig, axes, out, "lbfgs_iterations",
           f"Iterations of the acquisition optimizer, mean over the five restarts\n{REPLAY}\n{SEEDS}",
           method_keys(table))


def gradient_vs_relevance(tables: Path, out: Path) -> None:
    table = _replay_rows(tables, ("grad_start", "grad_stored", "spearman_grad_relevance"), over_t=True)
    methods = [method for method in METHODS if (table.method == method).any()]
    fig, axes, scopes = panels(table, common.FAMILIES, [
        "|gradient| at the starts\n(what AQ-act reads)", "|gradient| at the\nstored query",
        "rank correlation of\nthe latter and relevance"])
    for j, scope in enumerate(scopes):
        rows = table[table.family == scope]
        for ax, quantity in zip(axes[:2, j], ("grad_start", "grad_stored")):
            gradients = rows[(rows.quantity == quantity) & (rows["median"] > 0)]
            ax.set_yscale("log", nonpositive="clip")
            for x, method in enumerate(methods):
                for group, shift, face in (("active", -0.15, COLOR[method]), ("inactive", 0.15, "none")):
                    own = gradients[(gradients.method == method) & (gradients.group == group)]
                    for _, row in own.iterrows():
                        ax.vlines(x + shift, row.low, row.high, color=COLOR[method], lw=1.4)
                        ax.plot(x + shift, row["median"], "o", color=COLOR[method], mfc=face, ms=5)
        for x, method in enumerate(methods):
            ranks = rows[(rows.quantity == "spearman_grad_relevance") & (rows.method == method)]
            _intervals(axes[2, j], [(x, row["median"], row.low, row.high) for _, row in ranks.iterrows()],
                       method)
        for ax in axes[:, j]:
            _method_axis(ax, methods)
    finish(fig, axes, out, "gradient_vs_relevance",
           "Gradient of the acquisition value, median over a group's coordinates, and its rank correlation "
           f"with the median relevance\n{DRAWS}; the starts are one draw of the optimizer's randomness\n"
           "mean over a run's replayed t; points: median over seeds; lines: 95 % bootstrap interval over "
           "seeds; a median gradient of 0 is not shown\n"
           "oracle_S has neither gradient nor relevance off the active set, so its correlation is high by "
           "construction",
           [Line2D([], [], color=MUTED, marker="o", ls="", label="active"),
            Line2D([], [], color=MUTED, marker="o", mfc="none", ls="", label="inactive"),
            *method_keys(table)], xlabel=None)


# --- the kernel against the dimension ---


def _dimension_rows(tables: Path, n: int = 100) -> pd.DataFrame:
    path = Path(tables) / "kernel_dim_by_D.csv"
    table = _read(path)
    table = table[table.n == n]
    if table.empty:
        raise Skip(f"{path.name} has no rows at n = {n}")
    return table


def kernel_dim_heatmap(tables: Path, out: Path) -> None:
    table = _dimension_rows(tables)
    table = table[table.setting == "dense"]
    grids = {}
    for method in common.CELL_DIRS:
        site = "kernel_ell" if method in AMPLITUDE else "_kernel_inv_length_sq"
        rows = table[(table.cell == method) & (table.quantity == f"grad_lik_abs_mean__{site}")]
        if not rows.empty:
            sizes = rows.pivot(index="ell0", columns="D", values="median")
            grids[method] = np.log10(sizes.where(sizes > 0))
    if not grids:
        raise Skip("kernel_dim_by_D.csv has no likelihood gradient of a lengthscale")
    floor = -12.0  # below it the tables count a component as 0
    low = max(floor, min(np.nanmin(grid) for grid in grids.values()))
    high = max(np.nanmax(grid) for grid in grids.values())
    colors = plt.get_cmap("viridis").with_extremes(bad="#b0aea6")
    fig, axes = plt.subplots(1, len(grids), sharey=True, squeeze=False, layout="constrained",
                             figsize=(2.8 * len(grids) + 1.4, 4.6))
    for ax, (method, grid) in zip(axes[0], grids.items()):
        image = ax.imshow(np.ma.masked_invalid(grid), origin="lower", aspect="auto", cmap=colors, vmin=low,
                          vmax=high)
        ax.set_xticks(range(grid.shape[1]), [str(D) for D in grid.columns], rotation=90)
        ax.set_yticks(range(grid.shape[0]), [str(ell0) for ell0 in grid.index])
        ax.set_title(method)
        ax.grid(visible=False)
    axes[0, 0].set_ylabel("lengthscale of every coordinate, ell0")
    fig.colorbar(image, ax=axes[0].tolist(), extend="min" if low == floor else "neither",
                 label="log10 of the mean |gradient|")
    finish(fig, axes, out, "kernel_dim_heatmap",
           "Gradient of the log marginal likelihood in the lengthscale parameters, all D coordinates equally "
           "relevant, n = 100\n"
           "likelihood only; the prior's gradient is not included\n"
           "in the log lengthscale for the amplitude cells; for the lengthscale cells: half the gradient in the "
           "log lengthscale\n"
           "hyperparameters set, not fitted; median over the objectives",
           [Patch(color="#b0aea6", label="computed as 0: below about 1e-30")], xlabel="dimension D")


def offdiag_vs_D(tables: Path, out: Path) -> None:
    table = _dimension_rows(tables)
    settings = {"dense": "dense, ell0 = 0.5: all D\ncoordinates relevant (AL = AA)",
                "sparse": "sparse, ell0 = 0.5:\n5 coordinates relevant", "prior": "prior draws"}
    table = table[(table.setting == "prior") | (table.setting.isin(tuple(settings)) & (table.ell0 == 0.5))]
    labels = {"offdiag_sd_over_mean_diag": "off-diagonal sd\nover mean diagonal",
              "ratio": "information gain\nover its ceiling"}
    table = table[table.quantity.isin(tuple(labels))]
    if table.empty:
        raise Skip(f"kernel_dim_by_D.csv has no {' or '.join(labels)}")
    fig, axes = plt.subplots(2, 3, sharex=True, sharey="row", squeeze=False, layout="constrained",
                             figsize=(9.6, 5.8))
    table = table.rename(columns={"cell": "method"})
    for row, (quantity, label) in zip(axes, labels.items()):
        row[0].set_ylabel(label)
        for ax, setting in zip(row, settings):
            rows = table[(table.quantity == quantity) & (table.setting == setting)]
            for method in CELLS:
                own = rows[rows.method == method].sort_values("D")
                if not own.empty:
                    ax.fill_between(own.D, own.low, own.high, color=COLOR[method], alpha=0.12, lw=0)
                    ax.plot(own.D, own["median"], color=COLOR[method], marker=MARK[method], ms=4, lw=1.4)
            ax.set_xscale("log")
        row[0].set_ylim(bottom=0)  # shared, so only once the whole row is drawn
    for ax, title in zip(axes[0], settings.values()):
        ax.set_title(title)
    finish(fig, axes, out, "offdiag_vs_D",
           "How far the kernel matrix is from a diagonal one, against the dimension, n = 100\n"
           "hyperparameters set or drawn from the prior, not fitted; a diagonal matrix has 0 in the upper row "
           "and 1 in the lower\n"
           "PA's small sd does not mean a diagonal matrix where the hyperparameters are set: its entries lie "
           "around a constant above 0\n"
           "lines: median over the objectives; bands: 95 % bootstrap interval over them",
           method_keys(table, CELLS), xlabel="dimension D")


# --- the fits on Sobol designs ---


def lengthscale_vs_n(tables: Path, out: Path) -> None:
    table = load(tables, "lengthscale_vs_n")
    labels = {"within_contraction": "contraction within\na coordinate", "ks": "KS distance\nfrom the prior"}
    table = table[table.quantity.isin(tuple(labels)) & table.site.isin(("kernel_ell", "_kernel_inv_length_sq"))]
    if table.empty:
        raise Skip(f"lengthscale_vs_n.csv has no {' or '.join(labels)} of a lengthscale")
    table = table.rename(columns={"cell": "method", "n": "t"})  # the names that `draw` reads
    columns = [(family, method) for family in common.FAMILIES for method in common.CELL_DIRS
               if ((table.family == family) & (table.method == method)).any()]
    fig, axes = plt.subplots(2, len(columns), sharex=True, sharey="row", squeeze=False, layout="constrained",
                             figsize=(max(8.0, 1.7 * len(columns) + 1.2), 6.0))
    for column, (family, method) in zip(axes.T, columns):
        rows = table[(table.family == family) & (table.method == method)]
        column[0].set_title(f"{family}\n{SHORT[method]}\npassed {rows.share_fits_ok.mean():.2f}")
        for ax, quantity in zip(column, labels):
            ax.axhline(0.0, color=MUTED, lw=1)
            for group, style in (("active", "-"), ("inactive", "--")):
                draw(ax, rows[(rows.quantity == quantity) & (rows.group == group)], method, style)
    for ax, label in zip(axes[:, 0], labels.values()):
        ax.set_ylabel(label)
    finish(fig, axes, out, "lengthscale_vs_n",
           "Draws of the lengthscale against its prior, fits on Sobol designs of n points: 0 = as the prior\n"
           "amplitude cells: kernel_ell; lengthscale cells: the local scale of the inverse squared lengthscale\n"
           "draws the fits kept; passed: the share of the fits that passed the convergence check. Upper row: "
           "biased upward, read the contrast between the groups\n"
           f"{SEEDS}",
           [*method_keys(table, CELLS), style_key("-", "active"), style_key("--", "inactive")],
           xlabel="design size n")


def profile_active_inactive(tables: Path, out: Path) -> None:
    n, cells = 100, ("additive-amplitude", "product-lengthscale")
    parts = {"data_fit": "data fit", "penalty": "complexity penalty", "log_prior": "log prior"}
    key = ["family", "cell", "seed", "n", "role"]
    table = load(tables, "profile")
    own = load(tables, "profile_flatness")[[*key, *(f"own_{part}" for part in parts)]]
    table = table[(table.n == n) & table.cell.isin(cells)].merge(own, on=key)
    if table.empty:
        raise Skip(f"profile.csv has no rows of {' or '.join(cells)} at n = {n}")
    columns = [(cell, role) for cell in cells for role in ("active", "inactive")]
    styles = {"aligned3": "-", "decoupled": ":"}
    fig, axes = plt.subplots(3, len(columns), sharex="col", sharey="row", squeeze=False, layout="constrained",
                             figsize=(11.0, 7.6))
    for column, (cell, role) in zip(axes.T, columns):
        rows = table[(table.cell == cell) & (table.role == role)]
        column[0].set_title(f"{SHORT[cell]}, {role}")
        for ax, part in zip(column, parts):
            ax.set_xscale("log")
            for (family, _), profile in rows.groupby(["family", "seed"]):
                ax.plot(profile.grid_value, profile[part] - profile[f"own_{part}"], color=COLOR[cell],
                        ls=styles[family], lw=0.8, alpha=0.8)
        column[-1].set_xlabel("lengthscale" if cell in AMPLITUDE else "inverse squared lengthscale")
    for ax, label in zip(axes[:, 0], parts.values()):
        ax.set_ylabel(label)
    fits = table.drop_duplicates(["family", "cell", "seed"]).groupby("cell").share_fits_ok.mean()
    finish(fig, axes, out, "profile_active_inactive",
           f"Parts of the log density along one coordinate's lengthscale, fits on Sobol designs of n = {n} points\n"
           "all else fixed at the kept draw of largest log joint density, where each line is 0; one line per seed\n"
           f"share of these fits that passed the convergence check: "
           + ", ".join(f"{SHORT[cell]} {share:.2f}" for cell, share in fits.items()),
           [style_key(style, family) for family, style in styles.items()], xlabel=None)


FIGURES: tuple[Callable[[Path, Path], None], ...] = (
    boundary_by_iteration, boundary_bencher, inheritance, otsd_ratio, otsd_bencher, sampler_by_iteration,
    hyper_trajectories, hyper_trajectories_bencher, contraction, regret_vs_size, infogain_ratio,
    displacement_by_group, pool_provenance, lbfgs_iterations, gradient_vs_relevance,
    kernel_dim_heatmap, offdiag_vs_D, lengthscale_vs_n, profile_active_inactive)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: figures.py <out>", file=sys.stderr)
        return 2
    out = Path(argv[0])
    with plt.rc_context(STYLE):
        for figure in FIGURES:
            for suffix in ("png", "pdf"):
                (out / "figures" / f"{figure.__name__}.{suffix}").unlink(missing_ok=True)
            try:
                figure(out / "tables", out / "figures")
                print(f"{figure.__name__}: drawn", flush=True)
            except Skip as reason:
                print(f"{figure.__name__}: skipped, {reason}", flush=True)
            except Exception as error:  # one bad table must not cost the other figures
                plt.close("all")
                print(f"{figure.__name__}: FAILED, {type(error).__name__}: {error}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
