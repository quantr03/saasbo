"""The information gain of the kernel matrix against its ceiling (exploratory, analysis A6 c).

For n observations with kernel matrix K and noise variance s2, the information gain is
0.5 * logdet(I + K / s2). By Hadamard's inequality it is at most 0.5 * sum_i log(1 + K_ii / s2), which
it reaches exactly when K is diagonal. A ratio of 1 therefore means that the observations say nothing
about one another, the collapsed kernel matrix, and a ratio well below 1 that they do.

K is computed with the kernels of `sagp.gp`, on the inputs each fit saw and under the draws the loop
used, which are not called a posterior because many fits failed the convergence check.
`infogain_rows` has one row per draw and `fit_rows` reduces them to the one number per fit that is
reported; `hyper.summarize` takes those over seeds. Like `prior_draws.py`, this module imports `sagp`,
and with it jax, numpyro and torch.
"""
from __future__ import annotations

import sys
from collections.abc import Iterable
from pathlib import Path

import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
for path in (str(HERE), str(HERE.parents[1])):
    if path not in sys.path:
        sys.path.insert(0, path)

import common  # noqa: E402
from sagp.gp import KERNELS, MIN_INFERRED_NOISE_LEVEL, CellKey  # noqa: E402

_FIT = ("family", "method", "seed", "t")
_QUANTITIES = ("ig", "ceiling", "ratio", "offdiag_sd_over_mean_diag", "noise")


def _cell_key(method: str) -> CellKey:
    """The kernel of a method directory; the two MAP references have that of the product-lengthscale cell."""
    if method in ("dsp_map", "oracle_S"):
        return ("product", "lengthscale")
    return tuple(method.split("-"))


def info_gain(K: np.ndarray, noise: float) -> tuple[float, float]:
    """The information gain of the kernel matrix K (n, n) at the noise variance, and its ceiling.

    `LinAlgError` if I + K / noise is not positive definite, which no kernel matrix gives beyond
    rounding.
    """
    scaled = np.asarray((K + K.T) / 2, dtype=np.float64) / noise
    chol = np.linalg.cholesky(np.eye(len(scaled)) + scaled)
    return float(np.log(np.diag(chol)).sum()), float(0.5 * np.log1p(np.diag(scaled)).sum())


def kernel_matrix(
    method: str, X: np.ndarray, draws: dict[str, np.ndarray], s: int, active: np.ndarray | None
) -> np.ndarray:
    """The noise-free kernel matrix (n, n) of draw `s` on the rows of X (n, D), in float64.

    `active` is None except for `oracle_S`, whose draws hold the columns of S alone, in the order of
    S: it is then evaluated on `X[:, active]`. `ValueError` if the draws have neither D nor
    `len(active)` coordinates.
    """
    key = _cell_key(method)
    sites = ("a_sq", "kernel_ell") if key[1] == "amplitude" else ("outputscale", "kernel_inv_length_sq")
    params = {site: jnp.asarray(draws[site][s], dtype=jnp.float64) for site in sites}
    n_coordinates = len(params[sites[1]])
    if active is not None and n_coordinates == len(active):
        X = X[:, np.asarray(active)]
    if n_coordinates != X.shape[1]:
        raise ValueError(f"{method}: the draws have {n_coordinates} coordinates, X {X.shape[1]} and "
                         f"active {None if active is None else len(active)}")
    X = jnp.asarray(X, dtype=jnp.float64)
    return np.asarray(KERNELS[key][0](X, X, params))


def offdiag_sd_over_mean_diag(K: np.ndarray) -> float:
    """The standard deviation of the off-diagonal entries of K over the mean of its diagonal."""
    return float(K[~np.eye(len(K), dtype=bool)].std() / np.diag(K).mean())


def infogain_rows(run: common.Run, ts: Iterable[int] = common.T_GRID) -> list[dict]:
    """One row per draw of each fit at `ts` that the run holds; none for `sobol`, which has no model.

    The fit at t saw the first t points, so n = t. `noise` is the draw's, floored as BoTorch floors it
    for prediction, and `status` is the iteration's.
    """
    active = np.array(run.S) if run.method == "oracle_S" else None
    rows = []
    for t in ts:
        draws = common.load_draws(run, t) if run.n_init <= t < len(run.X) else None
        if draws is None:
            continue
        for s, noise in enumerate(draws["noise"]):
            noise = max(float(noise), MIN_INFERRED_NOISE_LEVEL)
            K = kernel_matrix(run.method, run.X[:t], draws, s, active)
            ig, ceiling = info_gain(K, noise)
            rows.append({"family": run.family, "method": run.method, "seed": run.seed, "t": t,
                         "draw": s, "n": t, "ig": ig, "ceiling": ceiling, "ratio": ig / ceiling,
                         "offdiag_sd_over_mean_diag": offdiag_sd_over_mean_diag(K), "noise": noise,
                         "status": run.rows[t - run.n_init]["status"]})
    return rows


def fit_rows(rows: list[dict]) -> list[dict]:
    """The rows of `infogain_rows` reduced to one per fit: each quantity's median over its draws.

    `n_draws` counts the draws, and `share_fits_ok` is 1.0 if the fit passed the convergence check and
    0.0 otherwise, so that its mean over fits is the share of them that passed.
    """
    fits: dict[tuple, list[dict]] = {}
    for row in rows:
        fits.setdefault(tuple(row[column] for column in _FIT), []).append(row)
    return [{**dict(zip(_FIT, key)), "n": fit[0]["n"],
             **{q: float(np.median([row[q] for row in fit])) for q in _QUANTITIES},
             "n_draws": len(fit), "share_fits_ok": float(fit[0]["status"] == "ok")}
            for key, fit in fits.items()]
