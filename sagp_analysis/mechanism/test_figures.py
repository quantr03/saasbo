"""Tests of `figures.py` on small hand-written tables with the columns `tier_a.py`, `acq_tables.py`,
`kernel_dim.py` and `ell_profile.py` write.

They need pandas and matplotlib, which the `saasbo` environment lacks, and are skipped there:

    /opt/anaconda3/bin/python -m pytest -q sagp_analysis/mechanism/test_figures.py -p no:cacheprovider
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("pandas")
pytest.importorskip("matplotlib")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import figures  # noqa: E402

FAMILIES, TASKS = ("aligned3", "aligned10"), ("rover", "mopta08")
CELLS = ("additive-amplitude", "product-lengthscale")
METHODS = (*CELLS, "dsp_map", "sobol")
TS = (20, 100, 199)
NAMES = ["boundary_by_iteration", "boundary_bencher", "inheritance", "otsd_ratio", "otsd_bencher",
         "sampler_by_iteration", "hyper_trajectories", "hyper_trajectories_bencher", "contraction",
         "regret_vs_size", "infogain_ratio"]
REPLAY_NAMES = ["displacement_by_group", "pool_provenance", "lbfgs_iterations", "gradient_vs_relevance"]
KERNEL_DIM_NAMES = ["kernel_dim_heatmap", "offdiag_vs_D"]
SOBOL_NAMES = ["lengthscale_vs_n", "profile_active_inactive"]
NAMES += REPLAY_NAMES + KERNEL_DIM_NAMES + SOBOL_NAMES
MODELS = (*CELLS, "dsp_map", "oracle_S")


def rows(scopes, methods, quantities, **grid):
    """The rows of a summarized table: one per scope, method, quantity and combination of `grid`."""
    table = [{"family": f, "method": m, "quantity": q, "median": 0.5, "low": 0.4, "high": 0.6,
              "n_seeds": 10} for f in scopes for m in methods for q in quantities]
    for column, values in grid.items():
        table = [{**row, column: value} for row in table for value in values]
    return table


def kernel_dim_rows():
    """`kernel_dim_by_D`: the likelihood's gradient is 10^-(k + 1) at the k-th D, and the full potential's
    and every other row that is not to be shown say 9."""
    table = []
    for cell in common.CELL_DIRS:
        site = "kernel_ell" if cell.endswith("amplitude") else "_kernel_inv_length_sq"
        for k, D in enumerate((10, 100, 1000)):
            for n in (20, 100):
                for setting, ell0s in (("dense", (0.1, 0.5)), ("sparse", (0.1, 0.5)), ("prior", ("",))):
                    for ell0 in ell0s:
                        for quantity, value in ((f"grad_lik_abs_mean__{site}", 10.0**-(k + 1)),
                                                (f"grad_abs_mean__{site}", 9.0),
                                                ("grad_lik_abs_mean__noise", 9.0),
                                                ("offdiag_sd_over_mean_diag", 0.3), ("ratio", 0.6)):
                            shown = n == 100 and (not quantity.startswith("grad") or setting == "dense") \
                                and not (quantity[0] in "or" and ell0 == 0.1)
                            value = value if shown else 9.0
                            table.append({"cell": cell, "D": D, "n": n, "setting": setting, "ell0": ell0,
                                          "quantity": quantity, "median": value, "low": 0.9 * value,
                                          "high": 1.1 * value, "n_reps": 10})
    return table


def lengthscale_vs_n_rows():
    """`lengthscale_vs_n`: within_contraction is 0.8 on the active group and 0.1 on the inactive one, ks 0.6 and
    0.2, and every row that is not to be shown says 9."""
    shown = {("active", "within_contraction"): 0.8, ("inactive", "within_contraction"): 0.1,
             ("active", "ks"): 0.6, ("inactive", "ks"): 0.2}
    table = []
    for cell in common.CELL_DIRS:
        sites = ("kernel_ell", "_a_sq") if cell.endswith("amplitude") else ("_kernel_inv_length_sq",)
        for family in ("aligned3", "decoupled"):
            for n in (30, 60, 100, 200):
                for group in ("active", "inactive"):
                    for site in sites:
                        for quantity in ("within_contraction", "ks", "contraction"):
                            value = shown.get((group, quantity), 9.0) if site != "_a_sq" else 9.0
                            table.append({"family": family, "cell": cell, "n": n, "group": group, "site": site,
                                          "quantity": quantity, "median": value, "low": value - 0.05,
                                          "high": value + 0.05, "n_seeds": 10,
                                          "share_fits_ok": 0.25 if family == "aligned3" else 0.75})
    return table


PROFILE_GRID = (0.1, 1.0, 10.0)


def profile_tables():
    """`profile` and `profile_flatness`: at n = 100 a part rises by k along the grid from a level that only the
    draw's own value removes. The other cells and n = 200 say 9 everywhere."""
    profile, flat = [], []
    for family in ("aligned3", "decoupled"):
        for cell in common.CELL_DIRS:
            for seed in (0, 1):
                for n in (100, 200):
                    for role in ("active", "inactive"):
                        key = {"family": family, "cell": cell, "seed": seed, "n": n, "role": role, "j": 3}
                        level = -100.0 * (seed + 1) if n == 100 else 9.0
                        step = 2.0 if role == "active" else 0.0
                        for k, value in enumerate(PROFILE_GRID):
                            profile.append({**key, "grid_value": value, "value": 9.0, "data_fit": level + step * k,
                                            "penalty": level - k, "log_prior": level + 3 * k,
                                            "share_fits_ok": seed})
                        flat.append({**key, "range_likelihood": 9.0, "range_log_prior": 9.0, "own_value": 0.5,
                                     "own_data_fit": level, "own_penalty": level, "own_log_prior": level,
                                     "share_fits_ok": seed})
    return profile, flat


@pytest.fixture
def out(tmp_path):
    profile, flat = profile_tables()
    tables = {
        "boundary_by_t": [
            *rows(FAMILIES, METHODS, ("share",), band=(0.0, 0.05), t=TS,
                  group=("active_opt_interior", "active_opt_bound", "inactive")),
            *rows(FAMILIES, METHODS, ("share_correct_end",), band=(0.0,), t=TS,
                  group=("active_opt_bound",)),
            *rows(TASKS, METHODS, ("share",), band=(0.0,), t=TS, group=("all", "dominant", "secondary"))],
        "inheritance_by_bin": rows(FAMILIES, METHODS, figures.KINDS, group=("active", "inactive"),
                                   t_bin=("20-39", "100-199", "40-99")),
        "otsd_by_t": [
            *rows(FAMILIES, METHODS, ("otsd", "ratio_to_sobol"), t=(19, *TS),
                  space=("full", "active", "inactive")),
            *rows(TASKS, METHODS, ("ratio_to_sobol",), t=TS, space=("full", "dominant", "secondary"))],
        "sampler_by_bin": rows(FAMILIES, CELLS, ("r_hat_max", "n_eff_min", "sat_lo", "sat_hi",
                                                 "share_excluded"), t_bin=("20-39", "40-59")),
        "trajectory_by_t": [row for scopes, groups in ((FAMILIES, ("active", "inactive")),
                                                       (TASKS, ("dominant", "secondary")))
                            for method, sites in (
                                ("additive-amplitude", ("a_sq", "kernel_ell")),
                                ("product-lengthscale", ("kernel_inv_length_sq", "lengthscale")),
                                ("dsp_map", ("kernel_inv_length_sq", "lengthscale")))
                            for row in rows(scopes, (method,), ("median", "q25"), t=TS, group=groups,
                                            site=sites)],
        "contraction_by_t": rows(FAMILIES, CELLS, ("contraction", "ks"), t=TS,
                                 group=("active", "inactive"), site=("kernel_ell", "_a_sq")),
        "regret": [{"family": f, "method": m, "seed": s, "t": t, "z": -s / 10}
                   for f in FAMILIES for m in (*METHODS, "oracle_S") for s in range(3) for t in TS],
        "size_contrast": [{"kind": "size", "method": "sobol", "t": 199, "difference": 0.1},
                          *({"kind": "oracle_gap", "family": f, "method": m, "t": 199, "median": 0.5,
                             "low": 0.2, "high": 0.7} for f in FAMILIES for m in METHODS)],
        "infogain_by_t": rows(FAMILIES, CELLS, ("ratio", "share_fits_ok"), t=TS),
        "acq_by_group": [
            *rows(FAMILIES, MODELS, ("share_moved", "share_moved_to_bound", "grad_start", "grad_stored"),
                  t=(*TS, "all"), group=("active", "inactive")),
            *rows(FAMILIES, MODELS, ("nit_mean", "spearman_grad_relevance"), t=(*TS, "all"),
                  group=("all",))],
        "acq_per_replay": [
            {"family": f, "method": m, "seed": s, "t": t, "start_sobol": 0.2, "start_perturb_all": 0.2,
             "start_raasp": 0.6, "winner_kind": ("sobol", "raasp")[s]}
            for f in FAMILIES for m in MODELS for s in (0, 1) for t in TS],
        "kernel_dim_by_D": kernel_dim_rows(),
        "lengthscale_vs_n": lengthscale_vs_n_rows(), "profile": profile, "profile_flatness": flat,
    }
    for name, table in tables.items():
        common.write_csv(tmp_path / "tables" / f"{name}.csv", table)
    return tmp_path


def drawn(out):
    return sorted(path.name for path in (out / "figures").glob("*") if path.stat().st_size > 0)


def test_every_figure_is_drawn(out, capsys):
    assert [figure.__name__ for figure in figures.FIGURES] == NAMES
    assert figures.main([str(out)]) == 0
    assert drawn(out) == sorted(f"{name}.{suffix}" for name in NAMES for suffix in ("png", "pdf"))
    assert "skipped" not in capsys.readouterr().out


def test_a_figure_without_its_table_is_skipped(out, capsys):
    for name in ("infogain_by_t", "boundary_by_t", "size_contrast"):
        (out / "tables" / f"{name}.csv").unlink()
    assert figures.main([str(out)]) == 0
    printed = capsys.readouterr().out
    assert "infogain_ratio: skipped, infogain_by_t.csv is absent" in printed
    assert "boundary_bencher: skipped, boundary_by_t.csv is absent" in printed
    assert "infogain_ratio.png" not in drawn(out) and "regret_vs_size.png" in drawn(out)


@pytest.mark.parametrize("text", ["", "\n"])
def test_an_empty_table_skips_its_figure_only(out, capsys, text):
    for name in ("infogain_by_t", "size_contrast"):
        (out / "tables" / f"{name}.csv").write_text(text)
    assert figures.main([str(out)]) == 0
    printed = capsys.readouterr().out
    assert "infogain_ratio: skipped, infogain_by_t.csv is empty" in printed
    assert "regret_vs_size: skipped, size_contrast.csv is empty" in printed
    assert printed.count(": drawn") == len(NAMES) - 2 and "FAILED" not in printed


def test_a_family_without_one_bin_is_drawn(out):
    table = [row for row in rows(FAMILIES, METHODS, figures.KINDS, group=("inactive",),
                                 t_bin=("20-39", "40-99"))
             if (row["family"], row["t_bin"]) != ("aligned10", "40-99")]
    common.write_csv(out / "tables" / "inheritance_by_bin.csv", table)
    figures.inheritance(out / "tables", out / "figures")
    assert "inheritance.png" in drawn(out)


def test_inheritance_stacks_five_parts_that_split_the_equal_ones(out, axes):
    share = {"share_equal": 0.6, "share_equal_interior": 0.05, "share_equal_bound": 0.55, "share_near": 0.1,
             "share_new_bound": 0.2, "share_other": 0.1}
    common.write_csv(out / "tables" / "inheritance_by_bin.csv", [
        {**row, "median": share[row["quantity"]]}
        for row in rows(FAMILIES, METHODS, share, group=("inactive",), t_bin=("20-39",))])
    figures.inheritance(out / "tables", out / "figures")
    for ax in axes():
        heights = [bar.get_height() for bar in ax.patches]
        assert heights[::len(METHODS)] == pytest.approx([0.05, 0.55, 0.1, 0.2, 0.1])  # one stack, summing to 1
    title = axes()[0].figure.get_suptitle()
    assert "interior" in title and "at the same bound" in title and "by chance" in title


def test_inheritance_is_not_drawn_from_a_table_without_the_split(out):
    set_rows(out, "inheritance_by_bin", lambda row: None if row["quantity"].startswith("share_equal_") else row)
    with pytest.raises(figures.Skip, match="share_equal_interior"):
        figures.inheritance(out / "tables", out / "figures")


def test_a_table_without_the_ratio_skips_its_figure(out, capsys):
    common.write_csv(out / "tables" / "infogain_by_t.csv", rows(FAMILIES, CELLS, ("ig",), t=TS))
    assert figures.main([str(out)]) == 0
    assert "infogain_ratio: skipped, infogain_by_t.csv has no ratio" in capsys.readouterr().out


def test_a_figure_that_is_not_drawn_leaves_no_earlier_file(out):
    assert figures.main([str(out)]) == 0
    other = out / "figures" / "by_hand.png"
    other.write_text("kept")
    (out / "tables" / "infogain_by_t.csv").unlink()  # skipped
    common.write_csv(out / "tables" / "otsd_by_t.csv", [{"family": "aligned3", "method": "sobol"}])  # fails
    assert figures.main([str(out)]) == 0
    gone = {"infogain_ratio", "otsd_ratio", "otsd_bencher"}
    assert drawn(out) == sorted(["by_hand.png", *(f"{name}.{suffix}" for name in set(NAMES) - gone
                                                  for suffix in ("png", "pdf"))])


def test_an_error_in_one_figure_does_not_stop_the_others(out, capsys):
    # A table without a column the figure needs: no known form of the driver's output.
    common.write_csv(out / "tables" / "otsd_by_t.csv", [{"family": "aligned3", "method": "sobol"}])
    assert figures.main([str(out)]) == 0
    printed = capsys.readouterr().out
    assert "otsd_ratio: FAILED, AttributeError" in printed
    assert "infogain_ratio: drawn" in printed and not figures.plt.get_fignums()


def test_regret_vs_size_without_oracle_runs(out):
    # As `merge` writes the table when no gap exists: without the column `family`.
    common.write_csv(out / "tables" / "size_contrast.csv",
                     [{"kind": "size", "method": "sobol", "t": 199, "difference": 0.1}])
    figures.regret_vs_size(out / "tables", out / "figures")
    assert "regret_vs_size.png" in drawn(out)


def test_without_any_table_all_figures_are_skipped(tmp_path, capsys):
    assert figures.main([str(tmp_path)]) == 0
    assert capsys.readouterr().out.count("skipped") == len(NAMES)


def test_every_figure_says_exploratory(out, monkeypatch):
    titles = []
    monkeypatch.setattr(figures.plt, "close", lambda fig: titles.append(fig.get_suptitle()))
    figures.main([str(out)])
    assert len(titles) == len(NAMES) and all("xploratory" in title for title in titles)


def test_the_style_covers_the_methods_and_families():
    assert set(figures.COLOR) == set(figures.SHORT) == {*common.CELL_DIRS, *common.REFERENCE_DIRS}
    assert set(figures.FLAB) == set(common.FAMILIES)


# --- the replays ---


@pytest.fixture
def axes(monkeypatch):
    """The axes of the next figure, which stays open after it is saved."""
    kept = []
    monkeypatch.setattr(figures.plt, "close", lambda fig: kept.append(fig))
    yield lambda: kept[-1].axes
    monkeypatch.undo()
    figures.plt.close("all")


def set_rows(out, name, change):
    """Rewrite a table with `change(row)`, a row or None to drop it."""
    table = figures.pd.read_csv(out / "tables" / f"{name}.csv").to_dict("records")
    common.write_csv(out / "tables" / f"{name}.csv", [row for row in map(change, table) if row])


def test_the_replay_figures_are_skipped_without_their_tables(out, capsys):
    for name in ("acq_by_group", "acq_per_replay"):
        (out / "tables" / f"{name}.csv").unlink()
    assert figures.main([str(out)]) == 0
    printed = capsys.readouterr().out
    for name in REPLAY_NAMES:
        table = "acq_per_replay" if name == "pool_provenance" else "acq_by_group"
        assert f"{name}: skipped, {table}.csv is absent" in printed
    assert printed.count(": drawn") == len(NAMES) - len(REPLAY_NAMES)


@pytest.mark.parametrize("name", ["displacement_by_group", "lbfgs_iterations", "gradient_vs_relevance"])
def test_a_replay_table_without_the_quantity_skips_its_figure(out, name):
    set_rows(out, "acq_by_group", lambda row: {**row, "quantity": "displacement"})
    with pytest.raises(figures.Skip, match="acq_by_group.csv has no"):
        getattr(figures, name)(out / "tables", out / "figures")


def test_displacement_reads_the_mean_over_t(out, axes):
    share = {"share_moved": 0.7, "share_moved_to_bound": 0.2}
    set_rows(out, "acq_by_group", lambda row: {
        **row, "median": share.get(row["quantity"], 0.5) if row["t"] == "all" else 0.9})
    figures.displacement_by_group(out / "tables", out / "figures")
    assert len(axes()) == 4  # active and inactive, on two families
    for ax in axes():
        assert [bar.get_height() for bar in ax.patches] == [0.7] * len(MODELS)
        [marks] = [line for line in ax.lines if line.get_marker() == "x"]
        assert list(marks.get_ydata()) == [0.2] * len(MODELS)


def test_pool_provenance_pools_the_replays_of_all_families(out, axes):
    # The winner is raasp on aligned3 and sobol on aligned10, and raasp starts have 0.6 everywhere.
    set_rows(out, "acq_per_replay", lambda row: {
        **row, "winner_kind": "raasp" if row["family"] == "aligned3" or row["seed"] == 1 else "sobol"})
    figures.pool_provenance(out / "tables", out / "figures")
    assert len(axes()) == 2 * len(TS)
    n = len(MODELS)
    for ax, expected in zip(axes(), [(0.2, 0.2, 0.6)] * len(TS) + [(0.25, 0.0, 0.75)] * len(TS)):
        heights = [bar.get_height() for bar in ax.patches]
        for k, share in enumerate(expected):  # sobol, perturb_all, raasp
            assert heights[k * n:(k + 1) * n] == pytest.approx([share] * n)


def test_lbfgs_iterations_leaves_out_the_mean_over_t(out, axes):
    figures.lbfgs_iterations(out / "tables", out / "figures")
    assert len(axes()) == 2
    for ax in axes():
        assert len(ax.lines) == len(MODELS)
        assert all(list(line.get_xdata()) == list(TS) for line in ax.lines)


def test_a_zero_gradient_is_left_out_of_the_log_axis(out, axes):
    # As for oracle_S, whose model is flat in the inactive coordinates.
    set_rows(out, "acq_by_group", lambda row: {**row, "median": 0.0, "low": 0.0, "high": 0.0}
             if (row["method"], row["group"]) == ("oracle_S", "inactive") else row)
    figures.gradient_vs_relevance(out / "tables", out / "figures")
    gradients, ranks = axes()[:4], axes()[4:]
    for ax in gradients:
        assert ax.get_yscale() == "log" and ax.get_ylim()[0] > 1e-3
        assert sum(len(line.get_xdata()) for line in ax.lines) == 2 * len(MODELS) - 1
    for ax in ranks:
        assert ax.get_yscale() == "linear"


def test_the_gradient_figure_shows_what_aq_act_reads_and_the_stored_query(out, axes):
    value = {"grad_start": 0.2, "grad_stored": 0.7, "spearman_grad_relevance": 0.4}
    set_rows(out, "acq_by_group", lambda row: {
        **row, "median": value.get(row["quantity"], 0.5) if row["t"] == "all" else 0.9})
    figures.gradient_vs_relevance(out / "tables", out / "figures")
    assert len(axes()) == 6  # three rows on two families
    for k, expected in enumerate((0.2, 0.7, 0.4)):
        for ax in axes()[2 * k:2 * k + 2]:
            assert {y for line in ax.lines for y in line.get_ydata()} == {expected}
    labels = [ax.get_ylabel() for ax in axes()[::2]]
    assert "starts" in labels[0] and "AQ-act" in labels[0]
    assert "stored query" in labels[1] and "AQ-act" not in labels[1]


# --- the kernel against the dimension ---


def test_the_heatmap_shows_the_dense_likelihood_gradient_of_each_cells_lengthscale(out, axes):
    # At D = 1000 and ell0 = 0.1 the product-lengthscale gradient is 0, and has no logarithm.
    set_rows(out, "kernel_dim_by_D", lambda row: {**row, "median": 0.0} if (
        row["cell"], row["D"], row["ell0"], row["quantity"]) == (
        "product-lengthscale", 1000, 0.1, "grad_lik_abs_mean___kernel_inv_length_sq") else row)
    figures.kernel_dim_heatmap(out / "tables", out / "figures")
    panels = axes()[:4]
    title = panels[0].figure.get_suptitle()
    assert "likelihood only; the prior's gradient is not included" in title
    assert "for the lengthscale cells: half the gradient in the log lengthscale" in title
    assert [ax.get_title() for ax in panels] == list(common.CELL_DIRS)
    for ax in panels:
        [image] = ax.images
        shown = image.get_array()
        assert shown.shape == (2, 3)  # ell0 by D
        rows = [[-1.0, -2.0, -3.0]] * 2
        if ax.get_title() == "product-lengthscale":
            assert bool(shown.mask[0, 2]) and shown.mask.sum() == 1
            shown = shown.filled(-3.0)
        assert figures.np.allclose(shown, rows)
        assert [label.get_text() for label in ax.get_xticklabels()] == ["10", "100", "1000"]
    assert [label.get_text() for label in panels[0].get_yticklabels()] == ["0.1", "0.5"]
    assert len({image.get_clim() for ax in panels for image in ax.images}) == 1  # one color scale


def test_offdiag_vs_D_reads_the_three_settings_at_n_100(out, axes):
    figures.offdiag_vs_D(out / "tables", out / "figures")
    assert len(axes()) == 6  # two quantities by three settings
    for ax, expected in zip(axes(), [0.3] * 3 + [0.6] * 3):
        assert ax.get_xscale() == "log" and len(ax.lines) == len(common.CELL_DIRS)
        for line in ax.lines:
            assert list(line.get_xdata()) == [10, 100, 1000] and set(line.get_ydata()) == {expected}


def test_no_line_of_offdiag_vs_D_leaves_its_panel(out, axes):
    # The panels of a row share the axis, and the largest values are not in the first one.
    larger = {"dense": 1.0, "sparse": 1.5, "prior": 3.0}
    set_rows(out, "kernel_dim_by_D", lambda row: {
        **row, **{c: row[c] * larger[row["setting"]] for c in ("median", "low", "high")}}
        if row["quantity"] == "offdiag_sd_over_mean_diag" else row)
    figures.offdiag_vs_D(out / "tables", out / "figures")
    for ax in axes():
        low, high = ax.get_ylim()
        assert low == 0 and all(low <= y <= high for line in ax.lines for y in line.get_ydata())


def test_the_dimension_figures_are_skipped_without_their_rows(out, capsys):
    set_rows(out, "kernel_dim_by_D", lambda row: row if row["n"] == 20 else None)
    assert figures.main([str(out)]) == 0
    printed = capsys.readouterr().out
    for name in KERNEL_DIM_NAMES:
        assert f"{name}: skipped, kernel_dim_by_D.csv has no rows at n = 100" in printed
    (out / "tables" / "kernel_dim_by_D.csv").unlink()
    with pytest.raises(figures.Skip, match="absent"):
        figures.kernel_dim_heatmap(out / "tables", out / "figures")


# --- the fits on Sobol designs ---


def test_lengthscale_vs_n_shows_each_cells_lengthscale_site_by_group(out, axes):
    figures.lengthscale_vs_n(out / "tables", out / "figures")
    panels = axes()
    assert len(panels) == 2 * 8  # two quantities by two families of four cells
    titles = [ax.get_title() for ax in panels[:8]]
    assert titles[0] == "aligned3\nAA\npassed 0.25" and titles[7] == "decoupled\nPL\npassed 0.75"
    for ax, expected in zip(panels, [(0.8, 0.1)] * 8 + [(0.6, 0.2)] * 8):
        lines = {line.get_linestyle(): line for line in ax.lines if len(line.get_xdata()) == 4}
        assert [set(lines[style].get_ydata()) for style in ("-", "--")] == [{value} for value in expected]
        assert all(list(line.get_xdata()) == [30, 60, 100, 200] for line in lines.values())
    assert "posterior" not in panels[0].figure.get_suptitle()


def test_the_profiles_are_shifted_to_zero_at_the_draws_own_value(out, axes):
    figures.profile_active_inactive(out / "tables", out / "figures")
    panels = axes()
    assert len(panels) == 3 * 4  # three parts by two cells of two roles
    assert [ax.get_title() for ax in panels[:4]] == [
        "AA, active", "AA, inactive", "PL, active", "PL, inactive"]
    expected = {"data_fit": ([0, 2, 4], [0, 0, 0]), "penalty": ([0, -1, -2],) * 2, "log_prior": ([0, 3, 6],) * 2}
    for row, parts in zip((panels[:4], panels[4:8], panels[8:]), expected.values()):
        for k, ax in enumerate(row):
            assert ax.get_xscale() == "log" and len(ax.lines) == 4  # two seeds of two families
            for line in ax.lines:
                assert list(line.get_xdata()) == list(PROFILE_GRID)
                assert list(line.get_ydata()) == parts[k % 2]
    title = panels[0].figure.get_suptitle()
    assert "n = 100" in title and "check: AA 0.50, PL 0.50" in title and "posterior" not in title


def test_the_sobol_figures_are_skipped_without_their_tables(out, capsys):
    for name in ("lengthscale_vs_n", "profile"):
        (out / "tables" / f"{name}.csv").unlink()
    assert figures.main([str(out)]) == 0
    printed = capsys.readouterr().out
    assert "lengthscale_vs_n: skipped, lengthscale_vs_n.csv is absent" in printed
    assert "profile_active_inactive: skipped, profile.csv is absent" in printed


def test_the_profile_figure_is_skipped_without_fits_at_n_100(out):
    set_rows(out, "profile", lambda row: row if row["n"] == 200 else None)
    with pytest.raises(figures.Skip, match="n = 100"):
        figures.profile_active_inactive(out / "tables", out / "figures")
