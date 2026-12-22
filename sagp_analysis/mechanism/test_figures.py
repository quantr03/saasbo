"""Tests of `figures.py` on small hand-written tables with the columns `tier_a.py` writes.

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


def rows(scopes, methods, quantities, **grid):
    """The rows of a summarized table: one per scope, method, quantity and combination of `grid`."""
    table = [{"family": f, "method": m, "quantity": q, "median": 0.5, "low": 0.4, "high": 0.6,
              "n_seeds": 10} for f in scopes for m in methods for q in quantities]
    for column, values in grid.items():
        table = [{**row, column: value} for row in table for value in values]
    return table


@pytest.fixture
def out(tmp_path):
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


def test_a_table_without_the_ratio_skips_its_figure(out, capsys):
    common.write_csv(out / "tables" / "infogain_by_t.csv", rows(FAMILIES, CELLS, ("ig",), t=TS))
    assert figures.main([str(out)]) == 0
    assert "infogain_ratio: skipped, infogain_by_t.csv has no ratio" in capsys.readouterr().out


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
