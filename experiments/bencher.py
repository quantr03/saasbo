"""experiments.bencher: a real task of the bencher service, as an objective `run_bo` can drive.

The bencher service (Papenmeier's `gaunab/bencher` container) evaluates the real-world problems of
the high-dimensional BO literature behind one gRPC endpoint: a point of the unit cube in, a value
to *minimise* out. `BencherObjective` gives one of its tasks the surface `sagp.bo.run_bo` and
`experiments.runlog` read from a `synthobj` objective -- `D`, a call, `observe`, `f_star` and
`labels` -- so the four cells and the references run on it through the same driver, and a task's
run directory differs from a synthetic family's in the objective alone.

Three things are different about a real task, and all three are stated here once. The loop
maximises, so the value is negated. Nothing is known about the task: `f_star` and `gamma` are NaN
and `S` is empty, which makes a run's `regret` column NaN and leaves `best_f` (minus the best raw
value) as the quantity to read. And an evaluation is a network call, so a point is sent once and
remembered: the loop asks for every point twice, once as `f` and once as `y`, and on a real task
the two are the same number -- also on rover, the one task here whose service is not deterministic,
where that number is one noisy evaluation.

`python -m experiments.bencher --task <name>` evaluates a task's midpoint twice and prints both
values: whether the service answers, whether the task is deterministic, and what a call costs.
"""
from __future__ import annotations

import argparse
import math
import os
import time
from collections.abc import Callable
from types import SimpleNamespace

import numpy as np

from synthobj.objective import BOX_TOL

# The tasks the study runs, and their dimensions (the service does not report them).
BENCHER_TASKS: dict[str, int] = {"mopta08": 124, "lasso-dna": 180, "rover": 60, "svm": 388}
# The tasks that do not return the same value twice. Measured with this module's probe on Triton
# (2026-12-15): mopta08 and lasso-dna repeat exactly; rover's two values at the midpoint, near 18,
# differ by about 2e-3. Its noise level is not known, so its label is NaN and not 0, and its
# `best_f` is the best of noisy observations.
_STOCHASTIC: frozenset[str] = frozenset({"rover"})
# The R2-D2 cells' constants (a, b, k) at each task's dimension. `sagp.gp`'s own (R2D2_A, R2D2_B,
# R2D2_K) are calibrated at D = 100 and are wrong elsewhere: at D = 180 they put the prior median
# of the active count at 41 where the half-Cauchy cells have 67. These are the same rule at the
# task's D -- `experiments.r2d2_prior_study.calibrate(CalibrationConfig(dim=D))`, point C_untied:
# the half-Cauchy cells' count median matched exactly, the quartile residual minimised over
# a, b >= 0.5 and k <= 1/2 -- computed on 2026-12-25 (at dim=100 the search returns the library's
# constants to the last digit). Quartiles of the count, R2-D2 against half-Cauchy: 8/22/37 against
# 10/22/39 at D = 60, 17/46/76 against 21/46/80 at 124, 26/67/112 against 30/67/116 at 180, and
# 58/143/242 against 65/143/249 at 388.
BENCHER_R2D2: dict[str, tuple[float, float, float]] = {
    "rover": (1.215558146251367, 0.9102755073167429, 0.5),
    "mopta08": (1.75, 0.7527442977589996, 0.48693861138535305),
    "lasso-dna": (2.275746338386083, 0.7288643395945543, 0.4986338444578878),
    "svm": (4.0820393249936915, 0.6785768360981096, 0.4984757572529973),
}


def _connect() -> Callable[[str, np.ndarray], float]:
    """`evaluate(task, row) -> the raw value to minimise`, on the service this process was given.

    The port is `BENCHER_SERVER_PORT` (default 50051) on the local host: the launcher exports that
    variable for the container, so the server and its clients cannot disagree. The client retries a
    failed call on its own (ten times, five seconds apart) and then raises. Imported here and
    nowhere else, so that everything but an evaluation works without the package.
    """
    from bencherscaffold.client import BencherClient
    from bencherscaffold.protoclasses.bencher_pb2 import Value, ValueType

    client = BencherClient(
        address="127.0.0.1", port=int(os.environ.get("BENCHER_SERVER_PORT", "50051"))
    )

    def evaluate(task: str, row: np.ndarray) -> float:
        point = [Value(type=ValueType.CONTINUOUS, value=float(v)) for v in row]
        return float(client.evaluate_point(benchmark_name=task, point=point))

    return evaluate


class BencherObjective:
    """One bencher task on [0,1]^D, to be maximised: minus the value the service returns.

    `evaluate(task, row) -> float` is the service; left as None, it is `_connect()`'s, made at the
    first evaluation rather than here, so that building the objective -- which `--dry-run` does --
    needs no server. `seed` is recorded in the labels and changes nothing: a task is one function.
    """

    def __init__(
        self,
        task: str,
        seed: int,
        *,
        evaluate: Callable[[str, np.ndarray], float] | None = None,
    ) -> None:
        self.task = task
        self.D = BENCHER_TASKS[task]
        self.f_star = math.nan
        self.labels = SimpleNamespace(
            family=task, seed=int(seed), S=(), gamma=math.nan,
            noise_sd=math.nan if task in _STOCHASTIC else 0.0,
        )
        self._evaluate = evaluate
        self._values: dict[bytes, float] = {}

    def __call__(self, X: np.ndarray) -> np.ndarray:
        """The task at `X` of shape `(n, D)` -> `(n,)`, or `(D,)` -> a scalar (0-d) array.

        The input contract is `SyntheticObjective.__call__`'s: `ValueError` on a wrong width, a
        non-finite entry or a point more than `BOX_TOL` outside the cube, and points within that
        tolerance clipped onto the face before they are sent.
        """
        points = np.asarray(X, dtype=float)
        single = points.ndim == 1
        if single:
            points = points[None, :]
        if points.ndim != 2 or points.shape[1] != self.D:
            raise ValueError(f"X must have {self.D} coordinates; got shape {np.shape(X)}")
        if not np.all(np.isfinite(points)):
            raise ValueError("X has non-finite entries")
        if np.any(points < -BOX_TOL) or np.any(points > 1.0 + BOX_TOL):
            raise ValueError(f"X lies outside the unit cube by more than {BOX_TOL}")
        values = np.array([self._value(row) for row in np.clip(points, 0.0, 1.0)], dtype=float)
        return values.reshape(()) if single else values

    def observe(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """What the loop observes at `X`: the task's own value, with nothing added and `rng` unused."""
        return self(X)

    def _value(self, row: np.ndarray) -> float:
        """Minus the service's value at one point, asked for once and remembered."""
        key = row.tobytes()
        if key not in self._values:
            if self._evaluate is None:
                self._evaluate = _connect()
            value = float(self._evaluate(self.task, row))
            # Not remembered and not returned: one NaN in `y` would make every later standardized
            # target NaN, in this run and in every resume of it.
            if not math.isfinite(value):
                raise ValueError(f"the bencher task {self.task!r} returned {value!r}")
            self._values[key] = -value
        return self._values[key]


def main(argv: list[str] | None = None) -> int:
    """Evaluate `--task`'s midpoint twice, straight on the service; 0 if both values are finite.

    Twice and not through `BencherObjective`, whose second call would be its own memory: the two
    raw values are the determinism check, and the two times separate a first call that downloads
    the task's data from the cost of an ordinary one.
    """
    parser = argparse.ArgumentParser(
        prog="python -m experiments.bencher",
        description="Evaluate a bencher task's midpoint twice and print both raw values.",
    )
    parser.add_argument("--task", required=True, choices=sorted(BENCHER_TASKS))
    args = parser.parse_args(argv)

    evaluate = _connect()
    x = np.full(BENCHER_TASKS[args.task], 0.5)
    values, seconds = [], []
    for _ in range(2):
        start = time.perf_counter()
        values.append(evaluate(args.task, x))
        seconds.append(time.perf_counter() - start)
    print(
        f"task={args.task} D={x.size} values={values[0]!r},{values[1]!r} "
        f"equal={values[0] == values[1]} seconds={seconds[0]:.3f},{seconds[1]:.3f}"
    )
    return 0 if all(math.isfinite(v) for v in values) else 1


if __name__ == "__main__":
    raise SystemExit(main())
