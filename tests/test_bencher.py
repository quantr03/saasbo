"""Tests for `experiments.bencher`: a bencher task as an objective of the study's own loop.

A bencher task is a real problem behind a gRPC service: it has no known optimum and no known
active set, it returns a value to *minimise*, and every evaluation is a network call. The adapter's
contracts are therefore the ones that let `experiments.run_bo` drive it unchanged: the sign is
flipped once, a point is sent to the service once however often the loop asks for it, nothing is
connected until a value is needed, and the labels a run directory records say "unknown" rather than
something plausible. The loop tests then run the adapter through the real `run` and `main`, since
"the driver needs no change" is a claim about them and not about the adapter.

No test here reaches a service: every objective is handed an `evaluate` of its own, and the tests
of the default path replace `_connect`. The tasks are the 5-dimensional "toy", registered for the
test's duration, so that a real MAP fit stays milliseconds.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from experiments import bencher
from experiments.bencher import BENCHER_TASKS, BencherObjective
from experiments.run_bo import main as run_bo_main
from experiments.run_bo import run

_D = 5
# The loop tests' reduced maximizer and budget, as in tests/test_run_bo.py.
_LOOP_KW = dict(raw_samples=64, num_restarts=1, sobol_every=5)
_N_INIT = 5


@pytest.fixture(autouse=True)
def toy_task(monkeypatch):
    """Register the 5-d "toy" task, and make any unintended connection fail at once."""
    monkeypatch.setitem(BENCHER_TASKS, "toy", _D)

    def no_connection():
        raise AssertionError("a test reached the bencher service")

    monkeypatch.setattr(bencher, "_connect", no_connection)


class Bowl:
    """A deterministic service: a value to minimise, with every point it was sent recorded."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, np.ndarray]] = []

    def __call__(self, task: str, row: np.ndarray) -> float:
        self.sent.append((task, np.array(row, dtype=float)))
        return float(np.sum((row - 0.3) ** 2))


class Counter:
    """A service that never returns the same value twice: what a stochastic task looks like."""

    def __init__(self) -> None:
        self.calls = 0
        self.sent: list[np.ndarray] = []

    def __call__(self, task: str, row: np.ndarray) -> float:
        self.calls += 1
        self.sent.append(np.array(row, dtype=float))
        return float(self.calls)


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


# --- the adapter ---


def test_the_value_is_the_negated_service_value():
    service = Bowl()
    objective = BencherObjective("toy", seed=0, evaluate=service)
    x = np.full(_D, 0.5)
    assert float(objective(x)) == pytest.approx(-_D * 0.2**2)
    assert service.sent[0][0] == "toy"


def test_shapes_follow_the_synthetic_objective():
    objective = BencherObjective("toy", seed=0, evaluate=Bowl())
    batch = np.random.default_rng(0).random((3, _D))
    values = objective(batch)
    assert values.shape == (3,) and values.dtype == np.float64
    single = objective(batch[0])
    assert isinstance(single, np.ndarray) and single.shape == ()
    assert float(single) == values[0]
    assert objective(np.empty((0, _D))).shape == (0,)


def test_a_point_is_sent_to_the_service_once():
    service = Bowl()
    objective = BencherObjective("toy", seed=0, evaluate=service)
    batch = np.random.default_rng(1).random((4, _D))
    objective(batch)
    for row in batch:  # the loop's second pass: one point at a time, as views of the same rows
        objective(row)
        objective.observe(row[None, :], np.random.default_rng(0))
    assert len(service.sent) == 4


def test_observe_is_the_value_itself_even_on_a_stochastic_service():
    service = Counter()
    objective = BencherObjective("toy", seed=0, evaluate=service)
    x = np.full(_D, 0.25)
    rng = np.random.default_rng(7)
    before = rng.bit_generator.state
    f = float(objective(x))
    y = objective.observe(x[None, :], rng)
    assert y.shape == (1,) and y[0] == f
    assert rng.bit_generator.state == before  # no noise is drawn for a real task
    assert service.calls == 1


def test_a_non_finite_service_value_raises_and_is_not_remembered():
    answers = iter([math.nan, 2.0])
    objective = BencherObjective("toy", seed=0, evaluate=lambda task, row: next(answers))
    x = np.full(_D, 0.5)
    with pytest.raises(ValueError, match="toy"):
        objective(x)
    assert float(objective(x)) == -2.0  # asked again, since the NaN was never the point's value


def test_points_are_clipped_into_the_cube_before_they_are_sent():
    service = Bowl()
    objective = BencherObjective("toy", seed=0, evaluate=service)
    objective(np.array([1.0 + 1e-12, -1e-12, 0.5, 0.0, 1.0]))
    sent = service.sent[0][1]
    assert sent.min() >= 0.0 and sent.max() <= 1.0


@pytest.mark.parametrize(
    "bad",
    [np.full(_D + 1, 0.5), np.full(_D, np.nan), np.full(_D, 1.5), np.full((2, 2, _D), 0.5)],
    ids=["wrong width", "non-finite", "outside the cube", "three axes"],
)
def test_bad_input_raises_before_anything_is_sent(bad):
    service = Bowl()
    objective = BencherObjective("toy", seed=0, evaluate=service)
    with pytest.raises(ValueError):
        objective(bad)
    assert service.sent == []


def test_labels_say_unknown_and_building_connects_to_nothing():
    objective = BencherObjective("toy", seed=3)  # `_connect` raises if it is reached
    assert objective.D == _D
    assert math.isnan(objective.f_star)
    labels = objective.labels
    assert (labels.family, labels.seed, tuple(labels.S), labels.noise_sd) == ("toy", 3, (), 0.0)
    assert math.isnan(labels.gamma)
    # Zero only where the task was measured to repeat exactly; rover does not.
    assert BencherObjective("mopta08", seed=0).labels.noise_sd == 0.0
    assert BencherObjective("lasso-dna", seed=0).labels.noise_sd == 0.0
    assert math.isnan(BencherObjective("rover", seed=0).labels.noise_sd)


def test_the_first_evaluation_connects_once(monkeypatch):
    service = Bowl()
    connections = []
    monkeypatch.setattr(bencher, "_connect", lambda: connections.append(1) or service)
    objective = BencherObjective("toy", seed=0)
    objective(np.full(_D, 0.5))
    objective(np.full(_D, 0.6))
    assert len(connections) == 1 and len(service.sent) == 2


def test_the_study_tasks_and_their_dimensions():
    assert {name: BENCHER_TASKS[name] for name in ("mopta08", "lasso-dna", "rover", "svm")} == {
        "mopta08": 124, "lasso-dna": 180, "rover": 60, "svm": 388,
    }


# --- the probe ---


def test_the_probe_evaluates_the_midpoint_twice_past_the_cache(monkeypatch, capsys):
    service = Counter()
    monkeypatch.setattr(bencher, "_connect", lambda: service)
    assert bencher.main(["--task", "toy"]) == 0
    assert service.calls == 2  # a cached second call would say nothing about determinism
    assert all(np.array_equal(row, np.full(_D, 0.5)) for row in service.sent)
    out = capsys.readouterr().out
    assert "task=toy" in out and "D=5" in out and "equal=False" in out


def test_the_probe_fails_on_a_non_finite_value(monkeypatch):
    # The launcher's readiness loop reads this exit code: a service that answers with NaN is not ready.
    monkeypatch.setattr(bencher, "_connect", lambda: lambda task, row: math.inf)
    assert bencher.main(["--task", "toy"]) == 1


# --- through the loop ---


def test_a_sobol_run_sends_each_of_its_points_once(tmp_path):
    service = Bowl()
    T = 12
    run_dir = run(
        BencherObjective("toy", seed=0, evaluate=service), "sobol", seed=0,
        T=T, n_init=_N_INIT, out_dir=tmp_path,
    )
    with np.load(run_dir / "checkpoint.npz") as data:
        X, y, f = data["X"], data["y"], data["f"]
    assert len(service.sent) == T
    assert np.array_equal(np.stack([row for _, row in service.sent]), X)
    assert np.array_equal(y, f)
    assert run_dir == tmp_path / "toy" / "sobol" / "seed00"


def test_a_model_run_records_unknowns_and_resumes(tmp_path):
    first = Bowl()
    run_dir = run(
        BencherObjective("toy", seed=1, evaluate=first), "dsp_map", seed=1,
        T=10, n_init=_N_INIT, out_dir=tmp_path, **_LOOP_KW,
    )
    assert len(first.sent) == 10

    again = Bowl()
    resumed = run(
        BencherObjective("toy", seed=1, evaluate=again), "dsp_map", seed=1,
        T=12, n_init=_N_INIT, out_dir=tmp_path, **_LOOP_KW,
    )
    assert resumed == run_dir
    assert len(again.sent) == 2  # the checkpoint carries the first ten: none is evaluated again

    rows = _read_rows(run_dir / "iterations.csv")
    assert [int(row["t"]) for row in rows] == list(range(_N_INIT, 12))
    assert all(math.isnan(float(row["regret"])) for row in rows)
    assert all(row["y"] == row["f"] for row in rows)
    best = [float(row["best_f"]) for row in rows]
    assert best == sorted(best)

    labels = json.loads((run_dir / "manifest.json").read_text())["objective"]
    assert (labels["family"], labels["D"], labels["S"], labels["noise_sd"]) == ("toy", _D, [], 0.0)
    assert math.isnan(labels["f_star"]) and math.isnan(labels["gamma"])


# --- the command line ---


def test_the_oracle_is_refused_on_a_task(tmp_path, capsys):
    out = tmp_path / "runs"
    code = run_bo_main(
        ["--family", "mopta08", "--seed", "0", "--cell", "oracle_S", "--out", str(out)]
    )
    assert code == 2
    assert "oracle_S" in capsys.readouterr().err
    assert not out.exists()


def test_a_dry_run_on_a_task_reports_its_dimension_and_connects_to_nothing(tmp_path, capsys):
    out = tmp_path / "runs"
    code = run_bo_main([
        "--family", "mopta08", "--seed", "0", "--cell", "product/lengthscale",
        "--out", str(out), "--dry-run",
    ])
    assert code == 0
    printed = capsys.readouterr().out
    cfg, end = json.JSONDecoder().raw_decode(printed)
    assert (cfg["family"], cfg["D"]) == ("mopta08", 124)
    assert "family=mopta08 D=124" in printed[end:]
    assert not out.exists()


def test_main_runs_a_task_at_the_tasks_own_dimension(tmp_path, monkeypatch):
    service = Bowl()
    monkeypatch.setattr(bencher, "_connect", lambda: service)
    out = tmp_path / "runs"
    code = run_bo_main([
        "--family", "toy", "--seed", "0", "--cell", "sobol", "--T", "8", "--n-init", "5",
        "--out", str(out),
    ])
    assert code == 0
    manifest = json.loads((out / "toy" / "sobol" / "seed00" / "manifest.json").read_text())
    assert manifest["D"] == _D and manifest["objective"]["D"] == _D  # not --D's default of 100
    assert len(service.sent) == 8


# --- the work lists ---


def test_the_work_lists_are_the_design_once(repo_root):
    """`slurm/bencher_work/*.txt` together: four cells x three tasks x seeds 0-4, and the two
    product cells on svm (added 2026-12-25), each run once.

    Two processes on one run directory corrupt it, and a mistyped cell or task costs a GPU task its
    start-up, so the lists are checked here rather than on the cluster.
    """
    runs = []
    for path in sorted((repo_root / "slurm" / "bencher_work").glob("*.txt")):
        for line in path.read_text().splitlines():
            line = line.split("#")[0].strip()
            if line:
                cell, task, seed = line.split()
                runs.append((cell, task, int(seed)))
    cells = ["additive/amplitude", "additive/lengthscale", "product/amplitude", "product/lengthscale"]
    design = {(c, t, s) for c in cells for t in ("mopta08", "lasso-dna", "rover") for s in range(5)}
    design |= {(c, "svm", s) for c in ("product/amplitude", "product/lengthscale") for s in range(5)}
    assert len(runs) == len(set(runs)) == 70
    assert set(runs) == design
