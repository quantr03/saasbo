"""A small runs tree with known answers, in the format `experiments/runlog.py` writes.

`build(root)` writes `<root>/<family>/<method>/seed##/` for the families `aligned3` and `aligned10`,
the methods `additive-amplitude`, `dsp_map` and `sobol`, and the seeds 0 and 1, with D = 6, T = 8 and
n_init = 3 (BO rows t = 3..7). Nothing is fitted and `synthobj` is not called: the family names are
borrowed, and the labels are set by hand for both: S = (1, 4), gamma = 0, f_star = 1.0 on `aligned3`
and 2.0 on `aligned10`, and `x_star(0)` = 1.0 on coordinate 1, 0.37 on coordinate 4, 0.5 elsewhere.

The queries of seed 0, the same for both families; an asterisk marks the active coordinates, and the
last column counts the inactive ones (0, 2, 3, 5) at exactly 0.0 or 1.0:

    every method         x_0   x_1*         x_2    x_3    x_4*   x_5
      t = 0  (design)    0.25  0.5          0.75   0.125  0.375  0.625
      t = 1  (design)    0.75  0.25         0.125  0.625  0.875  0.375
      t = 2  (design)    0.5   0.875        0.375  0.25   0.125  0.75

    additive-amplitude
      t = 3              1.0   0.875        0.375  0.25   0.5    0.75     1
      t = 4              1.0   1.0          0.0    0.0    0.5    1.0      4
      t = 5              1.0   0.0          0.0    0.0    0.25   1.0      4
      t = 6              1.0   1.0          0.0    0.25   1.0    0.75     2
      t = 7              1.0   0.99609375   0.0    0.25   0.5    0.625    2

    dsp_map
      t = 3              0.5   0.875        0.0    0.25   0.25   0.75     1
      t = 4              0.5   1.0          0.0    0.375  0.25   1.0      2
      t = 5              0.625 1.0          0.0    0.375  0.375  1.0      2
      t = 6              0.625 1.0          0.0    0.5    0.375  0.875    1
      t = 7              0.75  1.0          0.0    0.5    0.5    0.875    1

    sobol
      t = 3              0.125 0.625        0.25   0.75   0.625  0.5
      t = 4              0.625 0.125        0.75   0.25   0.125  0.875
      t = 5              0.375 0.375        0.5    0.5    0.875  0.25
      t = 6              0.875 0.75         0.625  0.875  0.25   0.125
      t = 7              0.1875 0.9375      0.3125 0.0625 0.5625 0.6875

Seed 1 holds 1 - X (exact in floating point, since every entry is a multiple of 1/256) and
`x_star(1)` = 1 - `x_star(0)`, so every count below holds for both seeds, with the two ends swapped.

Facts of `additive-amplitude`, seed 0, over the five BO rows:

- Inactive values at exactly 0.0 or 1.0: 1 + 4 + 4 + 2 + 2 = 13 of 20.
- Coordinate 1 (optimum at 1.0) is at a bound in 3 of 5 rows (t = 4, 5, 6), at the correct end in 2
  (t = 4, 6). Coordinate 4 (interior optimum) is at a bound in 1 of 5 (t = 6).
- The query at t = 3 equals the point t = 2 exactly in 4 of 6 coordinates (1, 2, 3, 5), moves
  coordinate 0 to 1.0, and moves coordinate 4 from 0.125 to 0.5.
- The earlier point with the most exactly equal coordinates is t = 2, 3, 4, 4, 6 for t = 3..7, with
  4, 2, 4, 3, 3 of 6 equal, where ties go to the later point. Two are ties: t = 6 also equals t = 3
  in 3 coordinates, and t = 7 also equals t = 3 and t = 4 in 3.
- Coordinate 1 of t = 7 is 0.00390625 (under 5e-3) from that of its parent t = 6.

The `sobol` runs, and every initial design, hold no value at exactly 0.0 or 1.0.

The noise-free values are the same for both seeds and families (F below), and y = f + 0.01 at even t
and f - 0.01 at odd t. The largest y is at t = 6 for `additive-amplitude`, t = 7 for `dsp_map`, and
t = 3 for `sobol`.

Artifacts: `additive-amplitude` has 16-draw samples and a `coords.csv`, `dsp_map` has one-draw samples
and a `coords.csv`, and `sobol` has neither. At t = 5 of `aligned3`, `dsp_map`, seed 0 both attempts at
the fit failed, and the files say so as the loop's do: `samples/t005.npz` and the six `coords.csv` rows
are absent, the status is "excluded" in `iterations.csv` and in the checkpoint, `reason` holds the
failure after the loop's prefix "exception: ", `acq_value` and `acq_wall_s` are NaN and `fit_calls` is 2. In a real run the query of such an
iteration is a Sobol point; here X keeps the hand-set row above, with its values at 0.0 and 1.0.
`p_active` is 0.9375 on S and 0.0625 off it, except that coordinate 0 has 0.5 at t = 7.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

FAMILIES = ("aligned3", "aligned10")
METHODS = ("additive-amplitude", "dsp_map", "sobol")
SEEDS = (0, 1)
D, T, N_INIT = 6, 8, 3
S = (1, 4)
F_STAR = {"aligned3": 1.0, "aligned10": 2.0}
ABSENT_SAMPLE = ("aligned3", "dsp_map", 0, 5)  # the failed fit: family, method, seed, t

_DESIGN = [
    [0.25, 0.5, 0.75, 0.125, 0.375, 0.625],
    [0.75, 0.25, 0.125, 0.625, 0.875, 0.375],
    [0.5, 0.875, 0.375, 0.25, 0.125, 0.75],
]
X = {
    "additive-amplitude": np.array(_DESIGN + [
        [1.0, 0.875, 0.375, 0.25, 0.5, 0.75],
        [1.0, 1.0, 0.0, 0.0, 0.5, 1.0],
        [1.0, 0.0, 0.0, 0.0, 0.25, 1.0],
        [1.0, 1.0, 0.0, 0.25, 1.0, 0.75],
        [1.0, 0.99609375, 0.0, 0.25, 0.5, 0.625],
    ]),
    "dsp_map": np.array(_DESIGN + [
        [0.5, 0.875, 0.0, 0.25, 0.25, 0.75],
        [0.5, 1.0, 0.0, 0.375, 0.25, 1.0],
        [0.625, 1.0, 0.0, 0.375, 0.375, 1.0],
        [0.625, 1.0, 0.0, 0.5, 0.375, 0.875],
        [0.75, 1.0, 0.0, 0.5, 0.5, 0.875],
    ]),
    "sobol": np.array(_DESIGN + [
        [0.125, 0.625, 0.25, 0.75, 0.625, 0.5],
        [0.625, 0.125, 0.75, 0.25, 0.125, 0.875],
        [0.375, 0.375, 0.5, 0.5, 0.875, 0.25],
        [0.875, 0.75, 0.625, 0.875, 0.25, 0.125],
        [0.1875, 0.9375, 0.3125, 0.0625, 0.5625, 0.6875],
    ]),
}
F = {
    "additive-amplitude": np.array([0.1, 0.2, 0.3, 0.4, 0.35, 0.6, 0.8, 0.75]),
    "dsp_map": np.array([0.1, 0.2, 0.3, 0.45, 0.5, 0.7, 0.85, 0.9]),
    "sobol": np.array([0.1, 0.2, 0.3, 0.5, 0.15, 0.25, 0.2, 0.4]),
}

# The columns of `experiments/runlog.py` (`_ROW_FIELDS`, `_COORD_FIELDS`), copied because importing
# that module loads jax and torch.
ROW_FIELDS = (
    "t", "method", "family", "seed", "y", "f", "best_obs", "best_f", "regret", "acq_value",
    "fit_wall_s", "acq_wall_s", "fit_calls", "nuts_attempts", "status", "reason",
    "r_hat_max", "r_hat_median", "frac_r_hat_below_1_05", "n_eff_min", "divergences",
    "num_steps_mean",
    "r_hat_max_native", "n_eff_min_native", "r_hat_max_ell", "n_eff_min_ell",
    "r_hat_max_global", "n_eff_min_global",
    "y_mean", "y_std", "sobol_computed",
)
COORD_FIELDS = ("t", "i", "native_median", "p_active", "sobol_hat")

_NUTS = {
    "r_hat_max": 1.5, "r_hat_median": 1.1, "frac_r_hat_below_1_05": 0.25, "n_eff_min": 6.0,
    "divergences": 0, "num_steps_mean": 63.0,
    "r_hat_max_native": 1.5, "n_eff_min_native": 6.0, "r_hat_max_ell": 1.2, "n_eff_min_ell": 20.0,
    "r_hat_max_global": 1.3, "n_eff_min_global": 10.0,
}


def x_star(seed: int) -> np.ndarray:
    """The hand-set maximizer of the fixture's objective at `seed`."""
    x = np.full(D, 0.5)
    x[1], x[4] = 1.0, 0.37
    return 1.0 - x if seed == 1 else x


def _draws(method: str) -> dict[str, np.ndarray]:
    """The sites of one fit: the AA schema with 16 draws, or the `dsp_map` schema with one."""
    on_S = np.isin(np.arange(D), S)
    if method == "dsp_map":
        ell = np.where(on_S, 0.5, 8.0)[None, :]
        return {"outputscale": np.ones(1), "mean": np.zeros(1), "noise": np.full(1, 1e-4),
                "kernel_inv_length_sq": ell**-2.0, "lengthscale": ell}
    spread = np.linspace(0.5, 1.5, 16)
    tausq = np.full(16, 0.25)
    local = spread[:, None] * np.where(on_S, 2.0, 0.004)
    return {"mean": np.zeros(16), "noise": np.full(16, 1e-4), "kernel_tausq": tausq, "_a_sq": local,
            "a_sq": tausq[:, None] * local, "kernel_ell": spread[:, None] * np.where(on_S, 0.5, 1.0)}


def _write_run(run_dir: Path, family: str, method: str, seed: int) -> None:
    run_dir.mkdir(parents=True)
    x = 1.0 - X[method] if seed == 1 else X[method]
    f = F[method]
    y = f + np.where(np.arange(T) % 2 == 0, 0.01, -0.01)
    label = method.replace("additive-", "additive/")
    is_cell, has_fit = method == "additive-amplitude", method != "sobol"
    failed = [(family, method, seed, t) == ABSENT_SAMPLE for t in range(T)]
    statuses = ["excluded" if is_cell or failed[t] else "ok" for t in range(N_INIT, T)]

    manifest = {
        "D": D, "T": T, "n_init": N_INIT, "family": family, "method": label, "seed": seed,
        "objective": {"D": D, "S": list(S), "f_star": F_STAR[family], "family": family,
                      "gamma": 0.0, "noise_sd": 0.01, "seed": seed},
        "alpha": None, "ell_prior": [0.0, 1.5],
        "env": {"jax_device": "cpu"},
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    np.savez(run_dir / "checkpoint.npz", X=x, y=y, f=f, t_done=T - 1,
             statuses=np.array(statuses, dtype="<U16"), config_hash="fixture")

    with (run_dir / "iterations.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, ROW_FIELDS + tuple(f"x_{j}" for j in range(D)))
        writer.writeheader()
        for t in range(N_INIT, T):
            best_f = float(f[: t + 1].max())
            reason = ("exception: RuntimeError: the fit failed twice, on both seeds" if failed[t]
                      else "r_hat_max 1.5 above 1.05, n_eff_min 6 below 50" if is_cell else "")
            queried = has_fit and not failed[t]
            writer.writerow({
                "t": t, "method": label, "family": family, "seed": seed,
                "y": float(y[t]), "f": float(f[t]), "best_obs": float(y[: t + 1].max()),
                "best_f": best_f, "regret": F_STAR[family] - best_f,
                "acq_value": -2.0 if queried else float("nan"),
                "fit_wall_s": 1.0, "acq_wall_s": float("nan") if failed[t] else 2.0,
                "fit_calls": 2 if failed[t] else int(has_fit),
                "nuts_attempts": int(is_cell), "status": statuses[t - N_INIT], "reason": reason,
                **{k: v if is_cell else float("nan") for k, v in _NUTS.items()},
                "y_mean": float(y[:t].mean()), "y_std": float(y[:t].std()),
                "sobol_computed": int(queried and t == T - 1),
                **{f"x_{j}": float(x[t, j]) for j in range(D)},
            })
    if not has_fit:
        return

    draws = _draws(method)
    native = draws["a_sq" if is_cell else "kernel_inv_length_sq"]
    (run_dir / "samples").mkdir()
    with (run_dir / "coords.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COORD_FIELDS)
        for t in range(N_INIT, T):
            if failed[t]:
                continue
            for j in range(D):
                p = 0.5 if (t, j) == (7, 0) else 0.9375 if j in S else 0.0625
                writer.writerow([t, j, float(np.median(native[:, j])), p, float("nan")])
            np.savez(run_dir / "samples" / f"t{t:03d}.npz", status=statuses[t - N_INIT],
                     nuts_attempts=int(is_cell), schema_version=2, **draws)


def build(root: Path) -> Path:
    """Write the tree described in the module docstring under `root` and return `root`."""
    for family in FAMILIES:
        for method in METHODS:
            for seed in SEEDS:
                _write_run(Path(root) / family / method / f"seed{seed:02d}", family, method, seed)
    return Path(root)
