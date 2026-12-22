"""Tests of `common.py` on the runs tree that `fixture.py` builds, whose docstring states its facts."""
from __future__ import annotations

import csv
import dataclasses
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(HERE)]

import common  # noqa: E402
import fixture  # noqa: E402

AA, DSP, SOBOL = fixture.METHODS


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    """The whole tree, shared by the tests that only read it."""
    return fixture.build(tmp_path_factory.mktemp("shared") / "runs")


@pytest.fixture
def run_dir(root, tmp_path):
    """A copy of one run (`aligned3`, `additive-amplitude`, seed 0) for a test to damage."""
    return shutil.copytree(root / "aligned3" / AA / "seed00", tmp_path / "seed00")


def edit_rows(run_dir, change):
    """Rewrite `iterations.csv` after `change` has altered its list of row dicts in place."""
    path = run_dir / "iterations.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    fields = list(rows[0])
    change(rows)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def edit_objective(run_dir, **labels):
    path = run_dir / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["objective"].update(labels)
    path.write_text(json.dumps(manifest))


def members(mask):
    return set(np.flatnonzero(mask).tolist())


# --- the fixture's own facts, which the tests of the later modules rest on ---


def test_fixture_facts():
    inactive = [0, 2, 3, 5]
    x = fixture.X[AA]
    bo = x[fixture.N_INIT:]
    assert int(np.isin(bo[:, inactive], (0.0, 1.0)).sum()) == 13 and bo[:, inactive].size == 20
    assert not np.isin(fixture.X[SOBOL], (0.0, 1.0)).any()
    assert (x[3] == x[2]).tolist() == [False, True, True, True, False, True]
    assert x[3, 0] == 1.0 and x[2, 0] == 0.5
    assert (x[:7] == x[7]).sum(axis=1).tolist() == [1, 0, 1, 3, 3, 2, 3]
    for m in fixture.METHODS:
        assert np.array_equal(1.0 - (1.0 - fixture.X[m]), fixture.X[m])


def test_fixture_failed_fit_is_logged_as_the_loop_logs_it(root):
    run = common.load_run(root / "aligned3" / DSP / "seed00")
    assert [r["status"] for r in run.rows] == ["ok", "ok", "excluded", "ok", "ok"]
    with np.load(run.dir / "checkpoint.npz") as data:
        assert data["statuses"].tolist() == [r["status"] for r in run.rows]
    row = run.rows[2]
    assert row["reason"].startswith("exception: RuntimeError: ")  # the prefix of `sagp/bo.py`
    assert (row["acq_value"], row["acq_wall_s"]) == ("nan", "nan")
    assert (row["fit_calls"], row["sobol_computed"]) == ("2", "0")


# --- the guard on --out ---


def test_guard_out_refuses_inside_runs(tmp_path):
    runs, bench = tmp_path / "runs", tmp_path / "bench"
    for out in (runs, runs / "a" / "b", bench / "x", tmp_path / "other" / ".." / "runs" / "a"):
        with pytest.raises(ValueError):
            common.guard_out(out, runs, bench)
    common.guard_out(tmp_path / "out", runs, bench)
    common.guard_out(tmp_path / "runs_mech", runs, bench)  # a shared name prefix is not containment


# --- loading a run ---


def test_load_run_reads_the_stored_format(root):
    run = common.load_run(root / "aligned3" / AA / "seed01")
    assert (run.family, run.method, run.seed) == ("aligned3", AA, 1)
    assert (run.D, run.n_init, run.S, run.f_star, run.gamma) == (6, 3, (1, 4), 1.0, 0.0)
    assert run.device == "cpu"
    assert np.array_equal(run.X, 1.0 - fixture.X[AA])
    assert run.y.shape == run.f.shape == (8,)
    assert [int(r["t"]) for r in run.rows] == [3, 4, 5, 6, 7]
    assert not any(k.startswith("x_") for k in run.rows[0])
    assert run.rows[0]["reason"] == "r_hat_max 1.5 above 1.05, n_eff_min 6 below 50"


def test_load_run_refuses_row_mismatch(run_dir):
    edit_rows(run_dir, lambda rows: rows[2].update(x_3="0.0000001"))
    with pytest.raises(ValueError, match="x_.*t = 5"):
        common.load_run(run_dir)


@pytest.mark.parametrize("change, message", [
    (lambda rows: rows.pop(), "rows"),
    (lambda rows: rows[1].update(t="3"), "rows"),
    (lambda rows: rows[4].update(regret="0.2001"), "regret"),
])
def test_load_run_refuses_missing_rows_and_wrong_regret(run_dir, change, message):
    edit_rows(run_dir, change)
    with pytest.raises(ValueError, match=message):
        common.load_run(run_dir)


def test_load_run_refuses_a_torn_last_row(run_dir):
    path = run_dir / "iterations.csv"
    path.write_text(path.read_text().rstrip().rsplit(",", 1)[0])
    with pytest.raises(ValueError, match="rows"):
        common.load_run(run_dir)


def test_load_run_refuses_an_unfinished_run(run_dir):
    path = run_dir / "checkpoint.npz"
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files}
    np.savez(path, **{**arrays, "t_done": 6})
    with pytest.raises(ValueError, match="t_done"):
        common.load_run(run_dir)


@pytest.mark.parametrize("damage", [
    lambda path: path.write_bytes(path.read_bytes()[:200]),  # truncated: not a zip file any more
    lambda path: path.write_bytes(b""),
    lambda path: np.savez(path, X=fixture.X[AA], t_done=7),  # y and f are missing
])
def test_load_run_refuses_a_damaged_checkpoint(run_dir, damage):
    damage(run_dir / "checkpoint.npz")
    with pytest.raises(ValueError, match="seed00: damaged"):
        common.load_run(run_dir)


def test_load_run_accepts_a_bencher_manifest(run_dir):
    edit_objective(run_dir, S=[], f_star=float("nan"), gamma=float("nan"))
    edit_rows(run_dir, lambda rows: [r.update(regret="nan") for r in rows])
    run = common.load_run(run_dir)
    assert run.S == () and np.isnan(run.f_star) and np.isnan(run.gamma)


def test_iter_runs_skips_absent_directories(root):
    runs = common.iter_runs(root, ("aligned3", "decoupled"), (SOBOL, AA), (0, 1, 2))
    assert [(r.family, r.method, r.seed) for r in runs] == [
        ("aligned3", SOBOL, 0), ("aligned3", SOBOL, 1), ("aligned3", AA, 0), ("aligned3", AA, 1)]


def test_inventory_counts_missing(root, tmp_path):
    root = shutil.copytree(root, tmp_path / "runs")
    edit_rows(root / "aligned3" / AA / "seed01", lambda rows: rows.pop())
    checkpoint = root / "aligned3" / SOBOL / "seed01" / "checkpoint.npz"
    checkpoint.write_bytes(checkpoint.read_bytes()[:200])
    rows = common.inventory(root, ("aligned3",), (AA, DSP, SOBOL), (0, 1, 2))
    assert list(rows[0]) == ["family", "method", "seed", "expected", "found", "complete",
                             "n_samples", "n_coords_rows", "reason"]
    assert [tuple(r.values())[1:-1] for r in rows] == [
        (AA, 0, 1, 1, 1, 5, 30),
        (AA, 1, 1, 1, 0, 5, 30),
        (AA, 2, 1, 0, 0, 0, 0),
        (DSP, 0, 1, 1, 1, 4, 24),
        (DSP, 1, 1, 1, 1, 5, 30),
        (DSP, 2, 1, 0, 0, 0, 0),
        (SOBOL, 0, 1, 1, 1, 0, 0),
        (SOBOL, 1, 1, 1, 0, 0, 0),
        (SOBOL, 2, 1, 0, 0, 0, 0),
    ]
    reasons = [r["reason"] for r in rows]
    assert "complete rows" in reasons[1] and "damaged" in reasons[7]
    assert reasons[2] == reasons[5] == reasons[8] == "no run directory"
    assert reasons[0] == reasons[3] == reasons[4] == reasons[6] == ""


def test_inventory_counts_the_rows_of_an_unreadable_coords_file(root, tmp_path):
    root = shutil.copytree(root, tmp_path / "runs")
    path = root / "aligned3" / AA / "seed00" / "coords.csv"
    path.write_bytes(path.read_bytes().replace(b"0.9375", b"\xff\xfe"))  # not UTF-8
    (row,) = common.inventory(root, ("aligned3",), (AA,), (0,))
    assert row["n_coords_rows"] == 30


# --- the draws ---


def test_load_draws_drops_non_float_and_returns_none_when_absent(root):
    run = common.load_run(root / "aligned3" / AA / "seed00")
    draws = common.load_draws(run, 3)
    assert set(draws) == {"mean", "noise", "kernel_tausq", "_a_sq", "a_sq", "kernel_ell"}
    assert draws["a_sq"].shape == (16, 6) and draws["noise"].shape == (16,)
    dsp = common.load_run(root / "aligned3" / DSP / "seed00")
    assert common.load_draws(dsp, 5) is None
    assert common.load_draws(dsp, 4)["lengthscale"].shape == (1, 6)
    assert common.load_draws(common.load_run(root / "aligned3" / SOBOL / "seed00"), 3) is None


def test_native_site(root):
    aa, dsp = (common.load_run(root / "aligned3" / m / "seed00") for m in (AA, DSP))
    assert common.native_site(common.load_draws(aa, 3)) == "a_sq"
    assert common.native_site(common.load_draws(dsp, 3)) == "kernel_inv_length_sq"
    with pytest.raises(ValueError):
        common.native_site({"mean": np.zeros(1)})


# --- the coordinate groups ---


def test_x_star_for_checks_f_star(root):
    from synthobj.families import make_family

    labels = make_family("aligned3", 0).labels
    fixture_run = common.load_run(root / "aligned3" / AA / "seed00")
    run = dataclasses.replace(fixture_run, D=100, S=labels.S, f_star=labels.f_star + 5e-5)
    assert np.array_equal(common.x_star_for(run, REPO), labels.x_star)
    for wrong in (labels.f_star + 2e-4, float("nan")):
        with pytest.raises(ValueError, match="f_star"):
            common.x_star_for(dataclasses.replace(run, f_star=wrong), REPO)


def test_labels_for_gives_the_pairs_with_the_maximizer(root):
    from synthobj.families import make_family

    labels = make_family("interaction_g0.50", 0).labels
    run = dataclasses.replace(common.load_run(root / "aligned3" / AA / "seed00"), D=100,
                              family="interaction_g0.50", S=labels.S, f_star=labels.f_star)
    x_star, pairs = common.labels_for(run, REPO)
    assert np.array_equal(x_star, labels.x_star) and pairs == labels.pairs and len(pairs) == 2
    with pytest.raises(ValueError, match="f_star"):
        common.labels_for(dataclasses.replace(run, f_star=labels.f_star + 2e-4), REPO)


def test_groups_split_by_x_star(root):
    run = common.load_run(root / "aligned3" / AA / "seed00")
    x_star = np.full(6, 0.5)
    x_star[1], x_star[4] = 1.0, 0.37
    groups = common.coordinate_groups(run, x_star)
    assert {k: members(v) for k, v in groups.items()} == {
        "active": {1, 4}, "inactive": {0, 2, 3, 5},
        "active_opt_bound": {1}, "active_opt_interior": {4}}
    assert all(v.dtype == bool and v.shape == (6,) for v in groups.values())
    assert set(common.coordinate_groups(run, None)) == {"active", "inactive"}


def test_groups_split_by_pairs(root):
    run = common.load_run(root / "aligned3" / AA / "seed00")
    run = dataclasses.replace(run, S=(0, 1, 2, 3, 4), gamma=0.5)
    groups = common.coordinate_groups(run, None, pairs=((0, 3), (1, 4)))
    assert members(groups["active_paired"]) == {0, 1, 3, 4}
    assert members(groups["active_unpaired"]) == {2}


def test_groups_refuse_true_split_without_S(root):
    run = dataclasses.replace(common.load_run(root / "aligned3" / AA / "seed00"), S=())
    with pytest.raises(ValueError):
        common.coordinate_groups(run, None)


def test_model_active(root):
    run = common.load_run(root / "aligned3" / AA / "seed00")
    assert members(common.model_active(run, 3)) == {1, 4}
    assert members(common.model_active(run, 7)) == {0, 1, 4}  # p_active = 0.5 counts as active
    assert common.model_active(run, 2) is None  # the initial design has no fit
    dsp = common.load_run(root / "aligned3" / DSP / "seed00")
    assert common.model_active(dsp, 5) is None  # both fit attempts failed
    assert members(common.model_active(dsp, 6)) == {1, 4}
    assert common.model_active(common.load_run(root / "aligned3" / SOBOL / "seed00"), 3) is None


def test_dominant_mask_rule(root):
    # 30 points, so the best 10 % are 3. The three points of largest y are 4, 11 and 20.
    base = common.load_run(root / "aligned3" / DSP / "seed00")
    best = [4, 11, 20]
    runs = []
    for seed in range(5):
        X, y = np.full((30, 6), 0.5), np.linspace(-1.0, 0.0, 30)
        y[best] = [3.0, 1.0, 2.0]
        X[29] = 1.0                            # high in order, but not among the best by y
        if seed < 3:
            X[[4, 11], 1] = [0.0, 1.0]         # on the border in 2 of the 3, in 3 of 5 seeds
        if seed < 2:
            X[best, 2] = 1.0                   # on the border in all 3, in only 2 of 5 seeds
        X[4, 3] = 1.0                          # on the border in 1 of the 3, in every seed
        X[best, 4] = 1.0 - 1e-6                # near the border is not on it
        X[best, 5] = 0.0                       # on the border in every seed
        runs.append(dataclasses.replace(base, X=X, y=y, seed=seed))
    assert common.dominant_mask(runs).tolist() == [True, False, True, True, True, False]
    assert common.dominant_mask(runs, min_seeds=2)[1]


def test_dominant_mask_needs_more_than_half(root):
    # The best two of eight points of the fixture's dsp_map run are t = 7 and t = 6.
    run = common.load_run(root / "aligned3" / DSP / "seed00")
    X = run.X.copy()
    X[6, 0] = 1.0  # exactly half of the best two
    mask = common.dominant_mask([dataclasses.replace(run, X=X)], top_frac=0.25, min_seeds=1)
    assert members(~mask) == {1, 2}


# --- intervals and tables ---


def test_seed_interval_of_constant_is_degenerate():
    assert common.seed_interval(np.full(10, 0.25)) == (0.25, 0.25, 0.25)


def test_seed_interval_brackets_the_median_and_repeats():
    x = np.arange(10.0)
    mid, lo, hi = common.seed_interval(x)
    assert mid == 4.5 and 0.0 <= lo < mid < hi <= 9.0
    assert common.seed_interval(x) == (mid, lo, hi)


def test_write_csv_takes_the_union_of_the_columns(tmp_path):
    path = tmp_path / "tables" / "a.csv"
    common.write_csv(path, [{"a": 1, "b": "x, y"}, {"a": 0.1, "c": 3}])
    with path.open(newline="") as handle:
        assert list(csv.reader(handle)) == [["a", "b", "c"], ["1", "x, y", ""], ["0.1", "", "3"]]
    with pytest.raises(ValueError):
        common.write_csv(path, [])
