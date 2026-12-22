"""Tests of what the nine Slurm scripts refuse and which paths they hand on, with every program stubbed.

A script runs under `bash` in a made-up `$WRKDIR`: `python`, `srun` and the figures' interpreter only append
their arguments to a log, and nothing is submitted. `readlink` is a stub too, because macOS lacks GNU's `-m`.
It keeps the property that matters here: `-f` fails where more than the last component is missing.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SLURM = HERE.parents[1] / "slurm"
SCRIPTS = {path.name: path for path in (*HERE.glob("*.sbatch"), *SLURM.glob("mech_*.sbatch"))}
TAKE_OUT = ("run_acq_tables.sbatch", "run_profile.sbatch", "mech_acq_replay.sbatch", "mech_sobol_fits.sbatch")
READLINK = """#!{python}
import os, sys
mode, path = sys.argv[1:]
real = os.path.realpath(path)
if mode == "-f" and not os.path.isdir(os.path.dirname(real)):
    sys.exit(1)
print(real)
"""


@pytest.fixture
def cluster(tmp_path):
    """`$WRKDIR` with the two checkouts that hold runs and the worktree, and the stubs beside it."""
    work, stubs = tmp_path / "work", tmp_path / "stubs"
    for folder in (stubs, work / "saasbo" / "runs", work / "saasbo-bencher" / "runs_bencher",
                   work / "saasbo-mechanism"):
        folder.mkdir(parents=True)
    repo = work / "saasbo-mechanism"
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "a"], check=True)
    log = f'#!/bin/bash\necho "$@" >> "{tmp_path}/calls"\n'
    for name, text in {"python": log, "srun": log, "figpy": log, "activate": "", "module": "#!/bin/bash\n",
                       "date": "#!/bin/bash\n", "hostname": "#!/bin/bash\n",
                       "readlink": READLINK.format(python=sys.executable)}.items():
        (stubs / name).write_text(text)
        (stubs / name).chmod(0o755)
    return tmp_path


def run(cluster, name, **env):
    """The finished script and the lines its programs were called with."""
    work = cluster / "work"
    env = {"PATH": f"{cluster / 'stubs'}:{os.environ['PATH']}", "WRKDIR": str(work), "STAMP": "stamp",
           "REPO": str(work / "saasbo-mechanism"), "FIG_PY": str(cluster / "stubs" / "figpy"),
           "SLURM_CPUS_PER_TASK": "1", "SLURM_ARRAY_TASK_ID": "0", **env}
    calls = cluster / "calls"
    calls.unlink(missing_ok=True)
    done = subprocess.run([shutil.which("bash"), str(SCRIPTS[name])], env=env, capture_output=True, text=True,
                          cwd=work / "saasbo-mechanism")
    return done, calls.read_text().splitlines() if calls.exists() else []


def short_commit(cluster):
    return subprocess.run(["git", "-C", str(cluster / "work" / "saasbo-mechanism"), "rev-parse", "--short", "HEAD"],
                          check=True, capture_output=True, text=True).stdout.strip()


def test_there_are_nine_scripts_and_each_parses():
    assert len(SCRIPTS) == 9
    for path in SCRIPTS.values():
        subprocess.run([shutil.which("bash"), "-n", str(path)], check=True)


def test_the_scripts_that_take_an_out_are_those_listed():
    assert {name for name, path in SCRIPTS.items() if "${OUT:-" in path.read_text()} == set(TAKE_OUT)


@pytest.mark.parametrize("name", TAKE_OUT)
@pytest.mark.parametrize("where", ["saasbo-bencher/runs_bencher", "saasbo/runs/new/directory", "saasbo", "link"])
def test_an_out_in_a_checkout_that_holds_runs_is_refused(cluster, name, where):
    work = cluster / "work"
    (work / "link").symlink_to(work / "saasbo" / "runs")
    if name.startswith("run_"):  # these ask for tables/ first
        (work / where / "tables").mkdir(parents=True)
    done, calls = run(cluster, name, OUT=str(work / where))
    assert done.returncode == 2 and "a checkout that holds runs" in done.stderr
    assert calls == []
    if where == "saasbo/runs/new/directory" and not name.startswith("run_"):
        assert not (work / "saasbo" / "runs" / "new").exists()


@pytest.mark.parametrize("name", TAKE_OUT)
def test_an_out_elsewhere_is_handed_on(cluster, name):
    # The name begins like that of a shared checkout, but is another directory.
    out = cluster / "work" / "saasbo-other" / "new"
    if name.startswith("run_"):
        (out / "tables").mkdir(parents=True)
    done, calls = run(cluster, name, OUT=str(out))
    assert done.returncode == 0, done.stderr
    assert calls and f"--out {out}" in calls[0]


@pytest.mark.parametrize("name", ["run_acq_tables.sbatch", "run_profile.sbatch", "run_kernel_dim_figures.sbatch"])
def test_a_stamp_without_tables_is_refused_outside_a_smoke(cluster, name):
    done, calls = run(cluster, name)
    assert done.returncode == 2 and "holds no tables/" in done.stderr and calls == []
    done, calls = run(cluster, name, SMOKE="1")
    assert done.returncode == 0 and "out/smoke-stamp" in calls[0], done.stderr
    (cluster / "work/saasbo-mechanism/sagp_analysis/mechanism/out/stamp/tables").mkdir(parents=True)
    done, calls = run(cluster, name)
    assert done.returncode == 0 and "out/stamp" in calls[0], done.stderr


@pytest.mark.parametrize("writer, options, reader, records", [
    ("mech_acq_replay.sbatch", {}, "run_acq_tables.sbatch", "acq_replay"),
    ("mech_acq_replay.sbatch", {"DEVICE": "gpu"}, None, "acq_replay_gpu"),
    ("mech_sobol_fits.sbatch", {}, "run_profile.sbatch", "sobol_fits"),
])
def test_the_smoke_records_carry_the_commit(cluster, writer, options, reader, records):
    root = cluster / "work" / "saasbo-mechanism" / "runs_mech" / "smoke" / short_commit(cluster) / records
    done, calls = run(cluster, writer, SMOKE="1", OUT="/ignored", **options)
    assert done.returncode == 0 and f"--out {root} " in calls[0], done.stderr
    if reader:
        done, calls = run(cluster, reader, SMOKE="1", OUT="/ignored")
        assert done.returncode == 0 and f"{root} " in calls[0], done.stderr
