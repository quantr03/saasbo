"""Tests of `sobol_fits.py` with `identify` or the sampler stubbed: no test runs NUTS.

`sobol_fits` loads jax, numpyro and torch, so it is imported in a fixture, when a test first needs it.
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

import common  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:`torch.jit.script` is deprecated:FutureWarning")

AA = "additive-amplitude"
SETTINGS = {"alpha", "fixed_noise", "nuts", "thresholds", "ell_prior"}


@pytest.fixture(scope="module")
def sobol_fits():
    import sobol_fits

    return sobol_fits


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def args(out, *more, family="aligned3", cell=AA):
    return ["--out", str(out), "--family", family, "--cell", cell, *more]


@pytest.fixture
def calls(sobol_fits, monkeypatch):
    """The calls of `identify`, which is replaced by a record of the right form with made-up draws."""
    import dataclasses
    from sagp.diagnostics import Diagnostics
    from sagp.gp import CELLS

    made = []

    def identify(objective, cell, n, seed, *, sobol_n, **fit_kwargs):
        made.append({"objective": objective, "cell": cell, "n": n, "seed": seed, "sobol_n": sobol_n,
                     "fit_kwargs": fit_kwargs})
        _, _, y_mean, y_std = sobol_fits.design(objective, n, seed)
        diag = {field.name: 1.25 for field in dataclasses.fields(Diagnostics)}
        diag |= {"divergences": 3, "passed": False, "reason": "r_hat_max 1.25, n_eff_min 4"}
        vectors = {"_a_sq", "a_sq", "kernel_ell"}
        return {"status": "excluded", "status_reason": diag["reason"], "nuts_attempts": 1,
                **{f"diag_{name}": value for name, value in diag.items()}, "wall_s": 2.5,
                "y_mean": y_mean, "y_std": y_std,
                "samples": {site: np.full((16, objective.D) if site in vectors else 16, float(n))
                            for site in CELLS[cell].sites}}

    monkeypatch.setattr(sobol_fits, "identify", identify)
    return made


def test_sobol_fits_cli_dry_run_lists_320(sobol_fits, calls, tmp_path, capsys):
    listed, counted = [], 0
    for family in sobol_fits.FAMILIES:
        for cell in common.CELL_DIRS:
            assert sobol_fits.main(args(tmp_path, "--dry-run", family=family, cell=cell)) == 0
            *fits, last = capsys.readouterr().out.splitlines()
            listed += fits
            counted += int(re.fullmatch(r"(\d+) fits", last)[1])
    assert counted == len(listed) == len(set(listed)) == 320
    assert not calls and not list(tmp_path.iterdir())


def test_a_fit_has_the_settings_of_the_bo_loop(sobol_fits, calls, tmp_path, monkeypatch):
    # What the loop passes to `fit` for a cell's run with the study's command line.
    from experiments import run_bo

    parsed = run_bo._build_parser().parse_args(
        ["--family", "aligned3", "--seed", "4", "--cell", "additive/amplitude", "--out", "x"])
    seen = {}
    monkeypatch.setattr(run_bo, "fit", lambda X, z, seed, cell, **kwargs: seen.update(kwargs))
    run_bo.surrogate_for(run_bo.resolve_config(parsed), None)(None, None, 0)
    assert set(seen) == SETTINGS

    assert sobol_fits.main(args(tmp_path, "--seeds", "4", "--ns", "30")) == 0
    [call] = calls
    assert call["fit_kwargs"] == seen
    assert (call["cell"], call["n"], call["seed"], call["sobol_n"]) == (("additive", "amplitude"), 30, 4, 64)
    labels = call["objective"].labels
    assert (labels.family, labels.D, call["objective"].seed) == ("aligned3", 100, 4)


def test_the_stored_data_are_those_identify_fits(sobol_fits, monkeypatch):
    from experiments import identify
    from synthobj.families import make_family

    class Stop(Exception):
        pass

    seen = []

    def fit(X, z, *_, **__):
        seen.append((X, z))
        raise Stop

    monkeypatch.setattr(identify, "fit", fit)
    objective = make_family("aligned3", 2, D=8)
    with pytest.raises(Stop):
        identify.identify(objective, ("additive", "amplitude"), 30, 2)
    X, z, _, _ = sobol_fits.design(objective, 30, 2)
    np.testing.assert_array_equal(X, seen[0][0])
    np.testing.assert_array_equal(z, seen[0][1])


def test_the_files_of_a_fit(sobol_fits, calls, tmp_path):
    from synthobj.families import make_family

    assert sobol_fits.main(args(tmp_path, "--seeds", "1", "--ns", "30,60")) == 0
    folder = tmp_path / "aligned3" / AA / "seed01"
    assert sorted(path.name for path in folder.iterdir()) == ["fits.csv", "n030.npz", "n060.npz"]
    rows = read(folder / "fits.csv")
    assert [row["n"] for row in rows] == ["30", "60"]
    row = rows[1]
    assert (row["family"], row["cell"], row["seed"], row["status"]) == ("aligned3", AA, "1", "excluded")
    assert row["status_reason"] == row["diag_reason"] == "r_hat_max 1.25, n_eff_min 4"
    assert (row["nuts_attempts"], row["diag_divergences"], row["wall_s"]) == ("1", "3", "2.5")
    assert row["diag_n_eff_min_ell"] == "1.25" and row["device"] and len(row["code_commit"]) == 9
    X, z, _, _ = sobol_fits.design(make_family("aligned3", 1, D=100), 60, 1)
    with np.load(folder / "n060.npz") as data:
        assert set(data.files) >= {"mean", "noise", "kernel_tausq", "_a_sq", "a_sq", "kernel_ell"}
        np.testing.assert_array_equal(data["X"], X)
        np.testing.assert_array_equal(data["z"], z)
        assert data["kernel_ell"].shape == (16, 100) and (data["kernel_ell"] == 60).all()
        assert data["diag_r_hat_max"] == 1.25 and "diag_reason" not in data.files


def test_resume_skips_complete_fits(sobol_fits, calls, tmp_path, capsys):
    folder = tmp_path / "aligned3" / AA / "seed00"
    again = args(tmp_path, "--seeds", "0", "--ns", "30,60,100")
    assert sobol_fits.main(again) == 0 and len(calls) == 3
    calls.clear()
    assert sobol_fits.main(again) == 0 and not calls  # every fit has its row and its npz

    (folder / "n060.npz").unlink()  # a row without its draws
    lines = (folder / "fits.csv").read_text().splitlines(keepends=True)
    (folder / "fits.csv").write_text("".join(lines[:-1]) + lines[-1][:40])  # a torn row for n = 100
    capsys.readouterr()
    assert sobol_fits.main([*again, "--dry-run"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "2 fits"
    assert sobol_fits.main(again) == 0
    assert [call["n"] for call in calls] == [60, 100]
    assert [row["n"] for row in read(folder / "fits.csv")] == ["30", "60", "100"]
    assert set(sobol_fits.read_fits(folder)) == {30, 60, 100}


def test_a_fit_that_raises_does_not_stop_the_others(sobol_fits, calls, tmp_path, monkeypatch, capsys):
    stub = sobol_fits.identify

    def identify(objective, cell, n, seed, **kwargs):
        if n == 30:
            raise FloatingPointError("no start")
        return stub(objective, cell, n, seed, **kwargs)

    monkeypatch.setattr(sobol_fits, "identify", identify)
    command, folder = args(tmp_path, "--seeds", "0", "--ns", "30,60"), tmp_path / "aligned3" / AA / "seed00"
    assert sobol_fits.main(command) == 1
    assert "no start" in capsys.readouterr().out
    failed, done = read(folder / "fits.csv")
    assert (failed["family"], failed["cell"], failed["seed"], failed["n"]) == ("aligned3", AA, "0", "30")
    assert (failed["status"], failed["status_reason"]) == ("error", "exception: FloatingPointError: no start")
    assert failed["device"] and failed["code_commit"] and failed["wall_s"] == ""
    assert (done["n"], done["status"]) == ("60", "excluded")
    assert set(sobol_fits.read_fits(folder)) == {60}  # those with draws
    assert set(sobol_fits.read_rows(folder)) == {30, 60}

    # A resubmission leaves it, as the same seed would raise again, and so ends with exit code 0.
    calls.clear()
    assert sobol_fits.main(command) == 0 and not calls
    printed = capsys.readouterr().out
    assert "1 fits raised earlier and are skipped" in printed and printed.splitlines()[-1] == "0 fits"
    monkeypatch.setattr(sobol_fits, "identify", stub)
    assert sobol_fits.main([*command, "--retry-errors"]) == 0
    assert [call["n"] for call in calls] == [30]
    assert [row["status"] for row in read(folder / "fits.csv")] == ["excluded", "excluded"]


@pytest.mark.parametrize("name", ["manifest.json", "checkpoint.npz"])
def test_a_directory_of_a_stored_run_is_refused(sobol_fits, calls, tmp_path, name):
    run = tmp_path / "aligned3" / AA / "seed01"
    run.mkdir(parents=True)
    (run / name).write_text("")
    with pytest.raises(ValueError, match="stored run"):
        sobol_fits.main(args(tmp_path, "--seeds", "0,1", "--ns", "30"))
    assert not calls and [path.name for path in tmp_path.rglob("*") if path.is_file()] == [name]


def test_resume_names_the_other_commits_of_the_rows_it_keeps(sobol_fits, calls, tmp_path, monkeypatch, capsys):
    command = args(tmp_path, "--seeds", "0,1", "--ns", "30,60")
    monkeypatch.setattr(sobol_fits, "_git_provenance", lambda: {"commit": "a" * 40})
    assert sobol_fits.main(command) == 0
    assert "another code_commit" not in capsys.readouterr().out
    assert sobol_fits.main(command) == 0
    assert "another code_commit" not in capsys.readouterr().out
    monkeypatch.setattr(sobol_fits, "_git_provenance", lambda: {"commit": "b" * 40})
    calls.clear()
    assert sobol_fits.main([*command[:-1], "30,100"]) == 0  # the rows of n = 60 were not asked for
    assert "2 complete rows from another code_commit are kept: aaaaaaaaa" in capsys.readouterr().out
    assert [call["n"] for call in calls] == [100, 100]


def test_a_record_of_other_data_is_refused(sobol_fits, calls, tmp_path, monkeypatch, capsys):
    stub = sobol_fits.identify
    monkeypatch.setattr(sobol_fits, "identify", lambda *a, **k: {**stub(*a, **k), "y_mean": 0.0})
    assert sobol_fits.main(args(tmp_path, "--seeds", "0", "--ns", "30")) == 1
    assert "not those of the fit" in capsys.readouterr().out and not list(tmp_path.rglob("*.npz"))
