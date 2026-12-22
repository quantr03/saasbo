"""Tests of `sampler.py`: hand-set sampler columns, and the row format on the tree of `fixture.py`."""
from __future__ import annotations

import dataclasses
import math
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(HERE)]

import common  # noqa: E402
import fixture  # noqa: E402
from sampler import (  # noqa: E402
    all_fits_summary, r2d2_pointer, sampler_rows, sampler_summary, saturation_bounds,
)

AA, DSP, SOBOL = fixture.METHODS
NAN = float("nan")


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return fixture.build(tmp_path_factory.mktemp("sampler") / "runs")


def row(seed, t, *, family="aligned3", method=AA, status="ok", steps=63.0, r_hat=1.2, ess=30.0,
        divergences=0.0, groups=(1.2, 1.1, 1.0)):
    """One row in the format of `sampler_rows`; `groups` is the R-hat of native, ell and global."""
    lo, hi = saturation_bounds(steps)
    return {
        "family": family, "method": method, "seed": seed, "t": t, "status": status,
        "excluded": float(status == "excluded"), "r_hat_max": r_hat, "n_eff_min": ess,
        "divergences": divergences, "num_steps_mean": steps,
        **dict(zip(("r_hat_max_native", "r_hat_max_ell", "r_hat_max_global"), groups)),
        "at_cap": NAN if math.isnan(steps) else float(steps >= 62), "sat_lo": lo, "sat_hi": hi,
    }


def by_quantity(table, **where):
    return {r["quantity"]: r for r in table if all(r[k] == v for k, v in where.items())}


# --- rows ---


def test_saturation_bounds():
    assert saturation_bounds(63.0) == (1.0, 1.0)
    assert saturation_bounds(31.0) == pytest.approx((0.0, 30 / 62))
    assert saturation_bounds(47.0) == pytest.approx((0.0, 46 / 62))
    assert saturation_bounds(62.7) == pytest.approx((0.7, 61.7 / 62))
    assert saturation_bounds(1.0) == (0.0, 0.0)
    assert all(math.isnan(bound) for bound in saturation_bounds(NAN))


def test_sampler_rows_of_a_cell(root):
    run = common.load_run(root / "aligned3" / AA / "seed01")
    rows = sampler_rows(run)
    assert [r["t"] for r in rows] == [3, 4, 5, 6, 7]
    assert rows[0] == {
        "family": "aligned3", "method": AA, "seed": 1, "t": 3, "status": "excluded", "excluded": 1.0,
        "r_hat_max": 1.5, "n_eff_min": 6.0, "divergences": 0.0, "num_steps_mean": 63.0,
        "r_hat_max_native": 1.5, "n_eff_min_native": 6.0, "r_hat_max_ell": 1.2,
        "n_eff_min_ell": 20.0, "r_hat_max_global": 1.3, "n_eff_min_global": 10.0,
        "at_cap": 1.0, "sat_lo": 1.0, "sat_hi": 1.0,
    }


@pytest.mark.parametrize("steps, at_cap", [("61.99", 0.0), ("62.0", 1.0), ("nan", NAN)])
def test_at_cap_threshold(root, steps, at_cap):
    run = common.load_run(root / "aligned3" / AA / "seed00")
    run = dataclasses.replace(run, rows=[{**run.rows[0], "num_steps_mean": steps}])
    assert sampler_rows(run)[0]["at_cap"] == pytest.approx(at_cap, nan_ok=True)


@pytest.mark.parametrize("stored", ["nan", "0"])
@pytest.mark.parametrize("method", [DSP, SOBOL])
def test_methods_without_a_sampler_have_nan(root, method, stored):
    # The stored files hold nan or 0 in the sampler's columns of these methods.
    run = common.load_run(root / "aligned3" / method / "seed00")
    run = dataclasses.replace(run, rows=[{**r, "num_steps_mean": stored} for r in run.rows])
    rows = sampler_rows(run)
    assert all(math.isnan(r[c]) for r in rows for c in ("at_cap", "sat_lo", "sat_hi"))
    assert [r["excluded"] for r in rows] == [0.0, 0.0, float(method == DSP), 0.0, 0.0]


# --- the summary over seeds ---


def test_group_with_largest_rhat():
    rows = [
        row(0, 20, groups=(1.5, 1.2, 1.3)),
        row(0, 21, groups=(1.1, 1.4, 1.3)),
        row(0, 22, groups=(1.1, NAN, 1.3)),            # no separate lengthscale group
        row(0, 23, groups=(1.1, float("inf"), 1.3)),   # an infinite value does not compete
        row(0, 24, groups=(NAN, NAN, NAN)),            # counts for no group, but as an iteration
    ]
    table = by_quantity(sampler_summary(rows))
    assert table["worst_group_native"]["median"] == pytest.approx(1 / 5)
    assert table["worst_group_ell"]["median"] == pytest.approx(1 / 5)
    assert table["worst_group_global"]["median"] == pytest.approx(2 / 5)


def test_tied_groups_count_for_the_first():
    rows = [row(0, 20, groups=(1.4, 1.4, 1.4)), row(0, 21, groups=(1.1, 1.3, 1.3))]
    table = by_quantity(sampler_summary(rows))
    assert [table[f"worst_group_{group}"]["median"] for group in ("native", "ell", "global")] == [
        1 / 2, 1 / 2, 0.0]


def test_summary_reduces_runs_before_seeds():
    # Of the fits of seeds 0, 1 and 2, the shares excluded are 3/3, 0/1 and 1/2, with median 1/2;
    # pooled over the fits the share would be 4/6.
    rows = [row(0, t, status="excluded", r_hat=r) for t, r in ((20, 1.0), (21, 1.1), (39, 3.0))]
    rows += [row(1, 20, r_hat=1.4, steps=47.0)]
    rows += [row(2, 20, r_hat=1.2, status="excluded"), row(2, 21, r_hat=1.4, steps=31.0)]
    table = by_quantity(sampler_summary(rows), t_bin="20-39")
    assert table["share_excluded"]["median"] == 0.5
    assert table["share_at_cap"]["median"] == 0.5
    assert table["r_hat_max"]["median"] == pytest.approx(1.3)  # the seeds have 1.1, 1.4 and 1.3
    assert table["r_hat_max"]["low"] == pytest.approx(1.1)
    assert table["r_hat_max"]["high"] == pytest.approx(1.4)
    assert table["sat_lo"]["median"] == 0.5
    assert table["n_eff_min"]["n_seeds"] == 3


def test_summary_skips_undefined_values():
    rows = [row(0, 20), row(0, 21, status="excluded", steps=NAN, r_hat=NAN), row(1, 20, steps=NAN)]
    table = by_quantity(sampler_summary(rows))
    assert table["share_at_cap"]["median"] == 1.0 and table["share_at_cap"]["n_seeds"] == 1
    assert table["r_hat_max"]["median"] == pytest.approx(1.2) and table["r_hat_max"]["n_seeds"] == 2
    assert table["share_excluded"]["median"] == pytest.approx(0.25)


def test_summary_bins():
    rows = [row(0, t) for t in (19, 20, 39, 40, 199)]
    assert list(dict.fromkeys(r["t_bin"] for r in sampler_summary(rows))) == [
        "20-39", "40-59", "180-199"]


def test_summary_on_fixture(root):
    runs = common.iter_runs(root, fixture.FAMILIES, fixture.METHODS, fixture.SEEDS)
    rows = [r for run in runs for r in sampler_rows(run)]
    table = sampler_summary(rows, width=3, origin=3)
    assert {(r["family"], r["method"], r["t_bin"]) for r in table} == {
        (family, AA, t_bin) for family in fixture.FAMILIES for t_bin in ("3-5", "6-8")}
    cell = by_quantity(table, family="aligned10", t_bin="6-8")
    assert {q: r["median"] for q, r in cell.items()} == {
        "share_excluded": 1.0, "share_at_cap": 1.0, "r_hat_max": 1.5, "n_eff_min": 6.0,
        "divergences": 0.0, "num_steps_mean": 63.0, "sat_lo": 1.0, "sat_hi": 1.0,
        "worst_group_native": 1.0, "worst_group_ell": 0.0, "worst_group_global": 0.0,
    }
    assert all(r["low"] == r["median"] == r["high"] and r["n_seeds"] == 2 for r in table)


# --- the pooled description ---


def test_all_fits_summary_pools_fits():
    rows = [row(0, 20, status="excluded", r_hat=1.6, ess=5.0), row(0, 21, r_hat=1.0, ess=50.0),
            row(1, 20, family="aligned10", status="excluded", r_hat=1.5, ess=6.0, steps=40.0),
            row(1, 21, family="aligned10", status="excluded", r_hat=1.7, ess=7.0),
            row(0, 20, method=DSP, steps=NAN, r_hat=NAN, ess=NAN)]
    assert all_fits_summary(rows) == [{
        "method": AA, "n_fits": 4, "share_excluded": 0.75,
        "median_r_hat_max": pytest.approx(1.55), "median_n_eff_min": pytest.approx(6.5),
        "share_at_cap": 0.75,
    }]


# --- the pointer ---


def test_r2d2_pointer_lists_existing_files():
    pointer = r2d2_pointer(REPO)
    paths = [pointer[k] for k in ("snapshot", "report", "tables", "thesis_table")]
    assert paths == [
        "sagp_analysis/r2d2/2026-10-02-1420", "sagp_analysis/r2d2/2026-10-02-1420/REPORT.md",
        "sagp_analysis/r2d2/2026-10-02-1420/tables", "docs/thesis/tables/study_twins.tex"]
    assert all((REPO / path).exists() for path in paths)
    assert pointer["n_tables"] == 66
    assert pointer["labels"] == [
        "subsec:exp-r2d2", "tab:exp-twins", "fig:exp-twin-over-t", "fig:exp-allocation"]


def test_r2d2_pointer_names_the_first_missing_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="2026-10-02-1420$"):
        r2d2_pointer(tmp_path)
    (tmp_path / "sagp_analysis/r2d2/2026-10-02-1420").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="REPORT.md$"):
        r2d2_pointer(tmp_path)
