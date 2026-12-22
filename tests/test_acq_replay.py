"""Tests for `experiments.acq_replay`: the acquisition optimizer re-run on a stored run's draws.

What the exploratory Tier B analysis needs of a replay, one contract per test. The recording
wrappers change nothing: `sagp.bo.propose_ei`, called without them on the same model and seeds,
returns the same point to the bit. Every candidate of the pool is attributed to the part of the
pool it came from. The gradients recorded are those of the acquisition value the loop maximized,
checked against finite differences and against a second implementation of the model in JAX. And
the command reads a stored run without writing to it, refuses one it cannot trust, and resumes.
Models are hand-made draws at n = 12 (no sampler); the stored runs are the loop tests' D = 5
problem, written by the loop itself. No test reads a real run.
"""
from __future__ import annotations

import csv
import json
import shutil
import subprocess
import warnings
from pathlib import Path

import botorch.generation.gen
import botorch.optim.initializers
import botorch.optim.optimize
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.exceptions.warnings import OptimizationWarning
from botorch.utils.sampling import draw_sobol_samples

from experiments import acq_replay
from experiments.acq_replay import (
    REPLAY_T, log_ei_by_draw, main, rebuild, recording, replay_acquisition, run_acq_replay,
)
from experiments.replay import dataset_at, load_source
from experiments.run_bo import run
from experiments.runlog import RunConfig
from sagp.bo import initial_design, iteration_rngs, propose_ei
from sagp.gp import CELLS, FittedGP, NUTSConfig, cell_kernel_diag, kernel_additive_amplitude
from synthobj.families import make_family


N = 12
CELL = ("additive", "amplitude")
RNGS = iteration_rngs(0, N)
# The study's maximizer, and one cut to its shape: what the optimizer reaches is beside the point
# of the tests that take the small one.
FULL = dict(raw_samples=512, num_restarts=5, maxiter=200)
SMALL = dict(raw_samples=16, num_restarts=5, maxiter=2)


def _cfg(D: int, **sizes: object) -> RunConfig:
    return RunConfig(
        family="aligned3", seed=0, D=D, method="/".join(CELL), T=200, n_init=N, **sizes
    )


def _data(D: int) -> tuple[np.ndarray, np.ndarray]:
    X = initial_design(D, N, 0)
    z = np.sin(4.0 * X[:, 0]) + X[:, 1]
    return X, (z - z.mean()) / z.std()


def _draws(L: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {
        "mean": rng.normal(0.0, 0.1, L),
        "noise": np.full(L, 0.05),
        "a_sq": rng.uniform(0.05, 0.5, (L, 6)),
        "kernel_ell": rng.uniform(0.3, 1.5, (L, 6)),
    }


def _fitted(L: int = 3, a_sq: np.ndarray | None = None) -> tuple[FittedGP, float]:
    """An additive/amplitude model at D = 6 on L hand-made draws, and the loop's incumbent."""
    X, z = _data(6)
    samples = _draws(L)
    if a_sq is not None:
        samples["a_sq"] = a_sq
    return FittedGP.from_draws(CELL, X, z, samples), float(z.max())


def _wide() -> tuple[FittedGP, float]:
    """A product/lengthscale model at D = 40 on two hand-made draws."""
    X, z = _data(40)
    rng = np.random.default_rng(0)
    rho = rng.uniform(0.01, 0.3, (2, 40))
    samples = {
        "mean": np.zeros(2), "noise": np.full(2, 0.05), "outputscale": np.array([1.0, 1.5]),
        "kernel_inv_length_sq": rho, "lengthscale": rho**-0.5,
    }
    return FittedGP.from_draws(("product", "lengthscale"), X, z, samples), float(z.max())


def _query(D: int = 6) -> np.ndarray:
    """A point off the design, standing for the stored query X[t]."""
    return np.random.default_rng(1).uniform(0.1, 0.9, D)


@pytest.fixture(scope="module")
def full_replay() -> dict[str, np.ndarray]:
    """One replay at the study's maximizer sizes, D = 6."""
    fitted, best_f = _fitted()
    return replay_acquisition(fitted, best_f, RNGS, _cfg(6, **FULL), _query())


@pytest.fixture(scope="module")
def wide_replay() -> dict[str, np.ndarray]:
    """One replay at D = 40, where BoTorch perturbs a subset of coordinates too; two iterations
    per restart, since only the pool is read."""
    fitted, best_f = _wide()
    cfg = _cfg(40, raw_samples=512, maxiter=2)
    return replay_acquisition(fitted, best_f, RNGS, cfg, _query(40))


# --- the recording ---


def test_replay_equals_propose_ei(full_replay):
    """The wrappers change nothing: the unwrapped call on an equal model returns the same bits."""
    fitted, best_f = _fitted()
    before = torch.random.get_rng_state()
    x, value = propose_ei(fitted, best_f, RNGS, N)
    assert np.array_equal(full_replay["x_replay"], x)
    assert full_replay["end_val"][full_replay["winner"]] == value
    replay_acquisition(fitted, best_f, RNGS, _cfg(6, **SMALL), _query())
    assert torch.equal(torch.random.get_rng_state(), before), "a replay moved the global generator"


def test_replay_equals_propose_ei_where_a_subset_is_perturbed(wide_replay):
    """The same at D = 40, where the second around-best sampler runs too."""
    fitted, best_f = _wide()
    x, _ = propose_ei(fitted, best_f, RNGS, N, maxiter=2)
    assert np.array_equal(wide_replay["x_replay"], x)


def _patched() -> list[object]:
    initializers = botorch.optim.initializers
    return [
        initializers.sample_truncated_normal_perturbations,
        initializers.sample_perturbed_subset_dims,
        initializers.initialize_q_batch,
        botorch.optim.optimize.gen_candidates_scipy,
    ]


def test_recording_restores_the_originals_also_when_the_body_raises():
    before = _patched()
    with pytest.raises(RuntimeError, match="inside"):
        with recording():
            assert all(now is not then for now, then in zip(_patched(), before))
            raise RuntimeError("inside")
    assert all(now is then for now, then in zip(_patched(), before))


def test_nit_is_the_iteration_count_scipy_reports(monkeypatch):
    """The callbacks counted per restart are L-BFGS-B's own `nit`."""
    reported = []
    process = botorch.generation.gen._process_scipy_result

    def spy(res, options):
        reported.append(res.nit)
        return process(res=res, options=options)

    monkeypatch.setattr(botorch.generation.gen, "_process_scipy_result", spy)
    fitted, best_f = _fitted()
    replay = replay_acquisition(
        fitted, best_f, RNGS, _cfg(6, raw_samples=16, maxiter=200), _query()
    )
    assert replay["nit"].tolist() == reported
    assert len(set(reported)) > 1, "every restart took the same count: nothing is told apart"


def test_a_retried_optimization_records_its_last_attempt(monkeypatch):
    """On an `OptimizationWarning` BoTorch draws a second pool and optimizes again; what it returns
    comes from that second attempt, so the record must hold it alone."""
    gen_candidates = botorch.optim.optimize.gen_candidates_scipy

    def flaky():
        calls = []

        def gen(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                warnings.warn("forced", OptimizationWarning)
            return gen_candidates(*args, **kwargs)

        return gen

    fitted, best_f = _fitted()
    monkeypatch.setattr(botorch.optim.optimize, "gen_candidates_scipy", flaky())
    with pytest.warns(RuntimeWarning, match="Trying again"):
        x, _ = propose_ei(fitted, best_f, RNGS, N, raw_samples=16, maxiter=2)
    monkeypatch.setattr(botorch.optim.optimize, "gen_candidates_scipy", flaky())
    with pytest.warns(RuntimeWarning, match="Trying again"):
        replay = replay_acquisition(fitted, best_f, RNGS, _cfg(6, **SMALL), _query())
    assert np.array_equal(replay["x_replay"], x)
    assert replay["n_pools"] == 2
    assert replay["start_X"].shape == (5, 6) and replay["nit"].shape == (5,)
    assert np.array_equal(replay["pool_X"][replay["start_idx"]], replay["start_X"])


def test_a_batched_optimization_is_refused():
    """With several restarts in one scipy call the callbacks cannot be told apart per restart."""
    fitted, best_f = _fitted()
    with pytest.raises(ValueError, match="batch_limit"):
        replay_acquisition(fitted, best_f, RNGS, _cfg(6, batch_limit=5, **SMALL), _query())


# --- the pool ---


def _counts(replay: dict[str, np.ndarray]) -> dict[str, int]:
    kinds, counts = np.unique(replay["pool_kind"], return_counts=True)
    return dict(zip(kinds.tolist(), counts.tolist()))


@pytest.mark.parametrize(
    "name, D, counts",
    [
        # Below D = 20 BoTorch perturbs every coordinate of all 512 around-best points.
        ("full_replay", 6, {"sobol": 512, "perturb_all": 512}),
        ("wide_replay", 40, {"sobol": 512, "perturb_all": 256, "raasp": 256}),
    ],
)
def test_pool_kinds_partition_the_pool(name, D, counts, request):
    replay = request.getfixturevalue(name)
    assert replay["pool_X"].shape == (1024, D) and replay["pool_val"].shape == (1024,)
    assert _counts(replay) == counts
    # The Sobol half against BoTorch's own draw from the iteration's seed.
    bounds = torch.stack([torch.zeros(D), torch.ones(D)])
    sobol = draw_sobol_samples(bounds=bounds, n=512, q=1, seed=RNGS.sobol_seed)[:, 0].numpy()
    assert np.array_equal(replay["pool_X"][replay["pool_kind"] == "sobol"], sobol)


def test_raasp_rows_copy_most_coordinates(wide_replay):
    """A raasp row keeps each coordinate of a best point with probability 1 - 20/D; a perturb_all
    row keeps none. At D = 40 that is 20 of 40 on average (the row counts are Binomial(40, 1/2))."""
    X, _ = _data(40)
    fitted, _ = _wide()
    mean = np.asarray(fitted.posterior(X)[0]).mean(axis=0)
    best = X[np.argmax(mean)]  # the best 5 % of 12 points is one point
    same = (wide_replay["pool_X"] == best).sum(axis=1)
    raasp, every = (same[wide_replay["pool_kind"] == kind] for kind in ("raasp", "perturb_all"))
    assert 19.0 < raasp.mean() < 21.0 and raasp.min() >= 5
    assert every.max() == 0
    near = wide_replay["pool_kind"] != "sobol"
    assert np.abs(wide_replay["pool_X"][near] - best).max() < 0.01  # sigma is 1e-3


def test_starts_and_winner_belong_to_the_pool_and_the_restarts(full_replay):
    r = full_replay
    assert np.array_equal(r["pool_X"][r["start_idx"]], r["start_X"])
    assert r["pool_val"].argmax() in r["start_idx"]  # initialize_q_batch always keeps the best
    assert r["winner"] == np.argmax(r["end_val"])
    assert np.array_equal(r["end_X"][r["winner"]], r["x_replay"])
    assert (r["end_val"] >= r["pool_val"][r["start_idx"]]).all()  # it maximizes


def test_reproduced_is_agreement_to_1e_6_in_every_coordinate():
    fitted, best_f = _fitted()
    x = replay_acquisition(fitted, best_f, RNGS, _cfg(6, **SMALL), _query())["x_replay"]
    inward = -1.0 if x[2] > 0.5 else 1.0
    for step, expected in ((0.0, True), (0.9e-6, True), (1.1e-6, False)):
        stored = x.copy()
        stored[2] += step * inward
        replay = replay_acquisition(fitted, best_f, RNGS, _cfg(6, **SMALL), stored)
        assert replay["reproduced"] == expected
        assert replay["max_abs_diff"] == pytest.approx(step, abs=1e-12)


# --- values and gradients ---


def test_log_ei_by_draw_matches_botorch():
    fitted, best_f = _fitted(L=4)
    acq = LogExpectedImprovement(model=fitted.model, best_f=best_f)
    for x in (torch.as_tensor(_query()), torch.zeros(6), torch.as_tensor(_data(6)[0][3])):
        by_draw = log_ei_by_draw(fitted, x, best_f).detach()
        assert by_draw.shape == (4,)
        mixture = torch.logsumexp(by_draw, 0) - np.log(4)
        assert abs(float(mixture) - float(acq(x[None, None, :]).detach())) < 1e-8


def test_the_mixture_gradient_is_the_weighted_sum_over_draws(full_replay):
    r = full_replay
    assert r["grad_stored_by_draw"].shape == (3, 6)
    assert r["ei_weight"].sum() == pytest.approx(1.0, abs=1e-12)
    assert np.ptp(r["ei_weight"]) > 0.01, "equal weights: the identity would not test them"
    np.testing.assert_allclose(
        r["ei_weight"] @ r["grad_stored_by_draw"], r["grad_stored"], rtol=1e-8, atol=1e-10
    )
    fitted, best_f = _fitted()
    ei = np.exp(log_ei_by_draw(fitted, torch.as_tensor(_query()), best_f).detach().numpy())
    np.testing.assert_allclose(r["ei_weight"], ei / ei.sum(), rtol=1e-10)


def test_gradients_are_those_of_the_maximized_value(full_replay):
    """Central differences of BoTorch's LogEI, at a start, at an end and at the stored query."""
    fitted, best_f = _fitted()
    acq = LogExpectedImprovement(model=fitted.model, best_f=best_f)

    def value(x: np.ndarray) -> float:
        with torch.no_grad():
            return float(acq(torch.as_tensor(x)[None, None, :]))

    r, h = full_replay, 1e-5
    assert r["val_stored"] == pytest.approx(value(_query()), abs=1e-12)
    points = [(r["start_X"][0], r["grad_start"][0]), (r["start_X"][4], r["grad_start"][4]),
              (r["end_X"][1], r["grad_end"][1]), (_query(), r["grad_stored"])]
    for x, grad in points:
        numeric = [(value(x + h * e) - value(x - h * e)) / (2 * h) for e in np.eye(6)]
        np.testing.assert_allclose(grad, numeric, atol=1e-5, rtol=1e-5)


def test_gradient_zero_for_zero_amplitude():
    a_sq = _draws(3)["a_sq"]
    a_sq[:, 3] = 0.0
    fitted, best_f = _fitted(a_sq=a_sq)
    replay = replay_acquisition(fitted, best_f, RNGS, _cfg(6, **SMALL), _query())
    assert replay["grad_stored"][3] == 0.0
    assert (replay["grad_start"][:, 3] == 0.0).all() and (replay["grad_end"][:, 3] == 0.0).all()
    assert (np.delete(replay["grad_stored"], 3) != 0.0).all()
    # A coordinate without a gradient is inherited from the start.
    assert np.array_equal(replay["end_X"][:, 3], replay["start_X"][:, 3])


def test_gradient_scales_with_amplitude():
    """d logEI / d x_3 = (d logEI / d k)(d k / d x_3), and only the second factor carries a_sq_3.

    The two factors come from a JAX implementation of the one-draw model on `sagp.gp`'s own
    kernels. Their product must be the recorded gradient at every a_sq_3, and the kernel's factor
    must scale exactly as a_sq_3 does. The first factor moves too, since the posterior does, so the
    gradient itself is proportional to a_sq_3 only once that no longer shapes the posterior.
    """
    X, z = _data(6)
    x, best_f = jnp.asarray(_query()), float(z.max())
    kernel_factors, recorded = [], []
    for scale in (1.0, 1e-3, 1e-6):
        draws = _draws(1)
        draws["a_sq"][0, 3] *= scale
        params = {site: jnp.asarray(draws[site][0]) for site in ("a_sq", "kernel_ell")}
        mean, noise = float(draws["mean"][0]), float(draws["noise"][0])
        K = kernel_additive_amplitude(jnp.asarray(X), jnp.asarray(X), params) + noise * jnp.eye(N)

        def kernel(x):  # (k(x, X), k(x, x))
            return jnp.append(
                kernel_additive_amplitude(x[None], jnp.asarray(X), params)[0],
                cell_kernel_diag(CELL, x[None], params)[0],
            )

        def log_ei(k):
            mu = mean + k[:-1] @ jnp.linalg.solve(K, jnp.asarray(z) - mean)
            sigma = jnp.sqrt(k[-1] - k[:-1] @ jnp.linalg.solve(K, k[:-1]))
            u = (mu - best_f) / sigma
            return jnp.log(sigma * (jax.scipy.stats.norm.pdf(u) + u * jax.scipy.stats.norm.cdf(u)))

        dk = jax.jacobian(kernel)(x)  # (N + 1, 6)
        fitted, _ = _fitted(L=1, a_sq=draws["a_sq"])
        replay = replay_acquisition(fitted, best_f, RNGS, _cfg(6, **SMALL), _query())
        expected = jax.grad(log_ei)(kernel(x)) @ dk
        np.testing.assert_allclose(replay["grad_stored"], expected, rtol=1e-7)
        kernel_factors.append(np.asarray(dk[:, 3]))
        recorded.append(replay["grad_stored"][3])
    for small, large in zip(kernel_factors[1:], kernel_factors):
        np.testing.assert_allclose(small, 1e-3 * large, rtol=1e-10)
    assert recorded[2] == pytest.approx(1e-3 * recorded[1], rel=0.1)


# --- a stored run ---


# The stored runs' maximizer: the study's five restarts, off fewer candidates.
_RUN_KW = dict(n_init=5, raw_samples=32, num_restarts=5, sobol_every=50, sobol_n=64)


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> Path:
    """A stored runs root, never written to: a cell (rows t = 5, 6) and the MAP references (5-7)."""
    root = tmp_path_factory.mktemp("runs")
    objective = make_family("aligned3", 0, D=5)
    for method, T in (("product/lengthscale", 7), ("dsp_map", 8), ("oracle_S", 8)):
        run(objective, method, seed=1, T=T, out_dir=root, nuts=NUTSConfig(16, 16, 4), **_RUN_KW)
    return root


@pytest.fixture(scope="module")
def additive_runs(tmp_path_factory) -> Path:
    """A second runs root: an additive/amplitude run, whose draws are `a_sq` and `kernel_ell`."""
    root = tmp_path_factory.mktemp("additive_runs")
    run(make_family("aligned3", 0, D=5), "additive/amplitude", seed=1, T=7, out_dir=root,
        nuts=NUTSConfig(16, 16, 4), **_RUN_KW)
    return root


def _dir(root: Path, method: str) -> Path:
    return root / "aligned3" / method.replace("/", "-") / "seed01"


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _head() -> str:
    """This checkout's HEAD, abbreviated as the replay records it."""
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True,
        check=True,
    ).stdout[:9]


def _snapshot(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _replay(runs: Path, out: Path, method: str = "product/lengthscale", ts=(5, 6)) -> Path:
    return run_acq_replay(runs, out, family="aligned3", seed=1, method=method, ts=ts)


@pytest.mark.parametrize(
    "root, method",
    [
        ("runs", "product/lengthscale"),
        ("additive_runs", "additive/amplitude"),
        ("runs", "dsp_map"),
        ("runs", "oracle_S"),
    ],
)
def test_a_replay_on_the_runs_device_reproduces_the_stored_query(root, method, tmp_path, request):
    """From the stored draws alone: the loop's point, and the acquisition value it logged there.

    A cell's model is rebuilt to the bit, so its winner is the stored query exactly. A MAP
    reference is rebuilt as another BoTorch class than the loop's, equal up to rounding, and
    restarts that differ only where the model is flat (off S, for the oracle) tie to rounding: the
    stored query is then the end of one of the restarts, not always of the winner.
    """
    runs = request.getfixturevalue(root)
    before = _snapshot(runs)
    replay_dir = _replay(runs, tmp_path, method)
    assert _snapshot(runs) == before
    assert replay_dir == _dir(tmp_path, method)
    rows = _rows(replay_dir / "acq_replay.csv")
    assert list(rows[0]) == [
        "t", "n", "method", "family", "seed", "device", "source_device", "reproduced",
        "max_abs_diff", "val_stored", "logged_acq_value", "acq_value_diff", "winner_kind",
        "n_sobol", "n_perturb_all", "n_raasp", "nit_0", "nit_1", "nit_2", "nit_3", "nit_4",
        "wall_s", "config_hash", "code_commit",
    ]
    source_hash = json.loads((_dir(runs, method) / "manifest.json").read_text())["config_hash"]
    stored = {row["t"]: row for row in _rows(_dir(runs, method) / "iterations.csv")}
    assert [row["t"] for row in rows] == ["5", "6"]
    for row in rows:
        assert (row["n"], row["method"], row["family"], row["seed"]) == (
            row["t"], method, "aligned3", "1")
        assert row["device"] == row["source_device"] == "cpu"
        assert row["config_hash"] == source_hash
        assert row["code_commit"] == _head()
        if "/" in method:
            assert row["reproduced"] == "True" and float(row["max_abs_diff"]) == 0.0
        assert row["logged_acq_value"] == stored[row["t"]]["acq_value"]
        assert abs(float(row["acq_value_diff"])) < 1e-10
        assert float(row["acq_value_diff"]) == (
            float(row["val_stored"]) - float(row["logged_acq_value"]))
        assert (row["n_sobol"], row["n_perturb_all"], row["n_raasp"]) == ("32", "32", "0")
        with np.load(replay_dir / f"t{int(row['t']):03d}.npz") as data:
            assert data["pool_kind"][data["start_idx"][data["winner"]]] == row["winner_kind"]
            assert [str(n) for n in data["nit"]] == [row[f"nit_{i}"] for i in range(5)]
            assert data["x_stored"].tolist() == [
                float(stored[row["t"]][f"x_{i}"]) for i in range(5)]
            assert data["config_hash"] == source_hash
            assert np.abs(data["end_X"] - data["x_stored"]).max(axis=1).min() < 1e-9


def test_rebuild_is_the_loops_model(runs):
    """The draws, the data and the incumbent of iteration t; the oracle keeps its coordinates."""
    source = load_source(_dir(runs, "product/lengthscale"))
    fitted, best_f = rebuild(source, 6)
    X, z, _, _ = dataset_at(source, 6)
    assert np.array_equal(np.asarray(fitted.X_train), X) and best_f == z.max()
    with np.load(source.dir / "samples" / "t006.npz") as data:
        assert np.array_equal(np.asarray(fitted.samples["lengthscale"]), data["lengthscale"])
    assert not {"status", "nuts_attempts", "schema_version"} & set(fitted.samples)
    oracle = load_source(_dir(runs, "oracle_S"))
    fitted, _ = rebuild(oracle, 6)
    assert fitted.active.tolist() == oracle.manifest["objective"]["S"]


def test_rebuild_builds_the_model_on_the_fits_device(runs, monkeypatch):
    """`fit` puts the model on `torch_device()`; `from_draws` alone would leave it on the CPU."""
    class Built(Exception):
        pass

    def cell_gp(train_X, train_Y, *args, **kwargs):
        raise Built(train_X.device.type, train_Y.device.type)

    monkeypatch.setattr(acq_replay, "torch_device", lambda: torch.device("meta"))
    monkeypatch.setattr("sagp.gp.CellGP", cell_gp)
    with pytest.raises(Built) as built:
        rebuild(load_source(_dir(runs, "product/lengthscale")), 6)
    assert built.value.args == ("meta", "meta")


def test_the_oracles_gradient_is_zero_off_its_coordinates(runs, tmp_path):
    replay_dir = _replay(runs, tmp_path, "oracle_S", ts=(7,))
    S = json.loads((_dir(runs, "oracle_S") / "manifest.json").read_text())["objective"]["S"]
    off = [i for i in range(5) if i not in S]
    with np.load(replay_dir / "t007.npz") as data:
        assert data["pool_X"].shape == (64, 5) and data["x_replay"].shape == (5,)
        for name in ("grad_start", "grad_end", "grad_stored", "grad_stored_by_draw"):
            assert data[name].shape[-1] == 5
            assert (data[name][..., off] == 0.0).all()
        assert (data["grad_start"][:, S] != 0.0).any(axis=0).all()
        assert np.array_equal(data["end_X"][:, off], data["start_X"][:, off])


def test_source_device_is_the_session_that_ran_t(runs, tmp_path):
    """A run resumed at t = 6 on another device: t = 5 keeps the first session's."""
    copy = tmp_path / "runs"
    shutil.copytree(runs, copy)
    run_dir = _dir(copy, "dsp_map")
    manifest = json.loads((run_dir / "manifest.json").read_text())
    manifest["resumed"] = [{"env": {**manifest["env"], "jax_device": "NVIDIA H200"}}]
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    lines = (run_dir / "log.txt").read_text().splitlines(keepends=True)
    at = next(i for i, line in enumerate(lines) if line.startswith("t=6 "))
    (run_dir / "log.txt").write_text("".join([*lines[:at], "resume at t=6\n", *lines[at:]]))
    rows = _rows(_replay(copy, tmp_path / "out", "dsp_map") / "acq_replay.csv")
    assert [row["source_device"] for row in rows] == ["cpu", "NVIDIA H200"]
    assert [row["device"] for row in rows] == ["cpu", "cpu"]


# --- refusals ---


def _nudge(run_dir: Path, name: str, index: object) -> None:
    path = run_dir / "checkpoint.npz"
    with np.load(path) as data:
        arrays = {key: data[key].copy() for key in data.files}
    arrays[name][index] += 1e-6
    np.savez(path, **arrays)


@pytest.mark.parametrize(
    "name, index, match", [("y", 0, "y_mean"), ("X", (6, 0), "row t=6")], ids=["y", "query"]
)
def test_rebuild_refuses_tampered_checkpoint(runs, tmp_path, name, index, match):
    """An observation the fit did not see is refused by `dataset_at`; so is a stored query that is
    not the point row t logged its acquisition value at. Nothing is written for any t."""
    copy = tmp_path / "runs"
    shutil.copytree(runs, copy)
    _nudge(_dir(copy, "product/lengthscale"), name, index)
    if name == "y":
        with pytest.raises(ValueError, match=match):
            rebuild(load_source(_dir(copy, "product/lengthscale")), 6)
    with pytest.raises(ValueError, match=match):
        _replay(copy, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("inside", ["", "aligned3"], ids=["the_runs_root", "a_directory_in_it"])
def test_out_inside_runs_is_refused(runs, inside):
    before = _snapshot(runs)
    with pytest.raises(ValueError, match="only read"):
        _replay(runs, runs / inside)
    assert _snapshot(runs) == before


def test_a_run_under_another_runs_path_is_refused(runs, tmp_path):
    copy = tmp_path / "runs"
    shutil.copytree(_dir(runs, "dsp_map"), _dir(copy, "oracle_S"))
    with pytest.raises(ValueError, match="not the run its path does"):
        _replay(copy, tmp_path / "out", "oracle_S")


def test_the_sobol_search_is_refused(runs, tmp_path):
    with pytest.raises(ValueError, match="no model"):
        _replay(runs, tmp_path / "out", "sobol")
    assert main(["--runs", str(runs), "--out", str(tmp_path / "out"), "--family", "aligned3",
                 "--seed", "1", "--method", "sobol"]) == 2


def _args(runs: Path, out: Path, method: str, *more: str) -> list[str]:
    return ["--runs", str(runs), "--out", str(out), "--family", "aligned3", "--seed", "1",
            "--method", method, *more]


def _edit_row(run_dir: Path, t: int, **changes: str) -> None:
    """Rewrite some columns of row t of a copied run's `iterations.csv`."""
    path = run_dir / "iterations.csv"
    rows = _rows(path)
    next(row for row in rows if row["t"] == str(t)).update(changes)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# What the loop logs when both fits raised, and when a fit succeeded and the proposer raised.
_RAISED = dict(status="excluded", reason="exception: RuntimeError: a, b", acq_value="nan")
_FIT_RAISED = dict(_RAISED, acq_wall_s="nan")
_PROPOSER_RAISED = dict(_RAISED, acq_wall_s="0.5")


@pytest.mark.parametrize("method", ["product/lengthscale", "dsp_map", "oracle_S"])
def test_a_t_whose_fit_raised_is_skipped(runs, tmp_path, capsys, method):
    """Every method alike: no model was left to store, so there is nothing to replay."""
    copy, out = tmp_path / "runs", tmp_path / "out"
    shutil.copytree(runs, copy)
    (_dir(copy, method) / "samples" / "t005.npz").unlink()
    _edit_row(_dir(copy, method), 5, **_FIT_RAISED)
    assert main(_args(copy, out, method, "--t", "5,6", "--dry-run")) == 0
    capsys.readouterr()
    assert main(_args(copy, out, method, "--t", "5,6")) == 0
    printed = capsys.readouterr().out
    assert [line for line in printed.splitlines() if line.startswith("t=5 ")] == [
        "t=5 skipped: no draws, the run's fit raised (exception: RuntimeError: a, b)"]
    assert "1 t skipped" in printed
    assert [row["t"] for row in _rows(_dir(out, method) / "acq_replay.csv")] == ["6"]


@pytest.mark.parametrize("method", ["product/lengthscale", "dsp_map", "oracle_S"])
@pytest.mark.parametrize("changes", [{}, _PROPOSER_RAISED], ids=["healthy_row", "proposer_raised"])
def test_missing_draws_of_a_fit_that_did_not_raise_fail(runs, tmp_path, method, changes):
    """The loop stored draws at that t, so their absence is damage: that t fails, in a dry run
    too, and the other is recorded all the same."""
    copy, out = tmp_path / "runs", tmp_path / "out"
    shutil.copytree(runs, copy)
    (_dir(copy, method) / "samples" / "t005.npz").unlink()
    _edit_row(_dir(copy, method), 5, **changes)
    with pytest.raises(RuntimeError, match=r"\[5\]"):
        main(_args(copy, out, method, "--t", "5,6", "--dry-run"))
    assert not out.exists()
    with pytest.raises(RuntimeError, match=r"\[5\]"):
        main(_args(copy, out, method, "--t", "5,6"))
    assert [row["t"] for row in _rows(_dir(out, method) / "acq_replay.csv")] == ["6"]


@pytest.mark.parametrize("method", ["additive/amplitude", "dsp_map"])
def test_the_loops_own_record_of_a_raised_fit_is_recognized(tmp_path, monkeypatch, method):
    """The row and the missing file as the loop itself leaves them, not as a test wrote them."""
    def raises(*args, **kwargs):
        raise RuntimeError("a, b")

    for name in ("fit", "fit_map"):
        monkeypatch.setattr(f"experiments.run_bo.{name}", raises)
    root = tmp_path / "runs"
    run(make_family("aligned3", 0, D=5), method, seed=1, T=6, out_dir=root, **_RUN_KW)
    assert main(_args(root, tmp_path / "out", method, "--t", "5")) == 0
    assert not list((tmp_path / "out").rglob("*.*"))


# --- resume, and the command line ---


def test_resume_skips_complete_rows(runs, tmp_path, monkeypatch):
    replayed = []
    original = acq_replay.replay_acquisition

    def spy(fitted, *args):
        replayed.append(fitted.X_train.shape[0])
        return original(fitted, *args)

    monkeypatch.setattr(acq_replay, "replay_acquisition", spy)
    replay_dir = _replay(runs, tmp_path, "dsp_map", ts=(5, 6, 7))
    first = _snapshot(replay_dir)
    assert replayed == [5, 6, 7]
    _replay(runs, tmp_path, "dsp_map", ts=(5, 6, 7))
    assert replayed == [5, 6, 7] and _snapshot(replay_dir) == first

    # A torn row for t = 7 beside its npz, and a complete row for t = 5 without one: both redone.
    path = replay_dir / "acq_replay.csv"
    path.write_text(path.read_text().rstrip("\r\n")[:-4])
    (replay_dir / "t007.npz").write_bytes(b"torn")
    (replay_dir / "t005.npz").unlink()
    replayed.clear()
    _replay(runs, tmp_path, "dsp_map", ts=(5, 6, 7))
    assert replayed == [5, 7]
    assert sorted(row["t"] for row in _rows(path)) == ["5", "6", "7"]
    again = _snapshot(replay_dir)
    assert set(again) == set(first)
    with np.load(replay_dir / "t007.npz") as data:
        assert data["reproduced"]


def test_resume_refuses_rows_of_another_source_run(runs, tmp_path):
    """The directory's path names no configuration, so rows of another run are refused by hash."""
    replay_dir = _replay(runs, tmp_path, "dsp_map", ts=(5,))
    path = replay_dir / "acq_replay.csv"
    source_hash = _rows(path)[0]["config_hash"]
    path.write_text(path.read_text().replace(source_hash, "0" * 64))
    before = _snapshot(replay_dir)
    with pytest.raises(ValueError, match=f"{'0' * 64}.*{source_hash}"):
        _replay(runs, tmp_path, "dsp_map", ts=(6,))
    assert _snapshot(replay_dir) == before


def test_code_commit_is_unknown_without_git(runs, tmp_path, monkeypatch):
    monkeypatch.setattr(
        acq_replay, "_git_provenance", lambda: {"commit": "unknown", "dirty": None}
    )
    rows = _rows(_replay(runs, tmp_path, "dsp_map", ts=(5,)) / "acq_replay.csv")
    assert [row["code_commit"] for row in rows] == ["unknown"]


def test_dry_run_checks_and_writes_nothing(runs, tmp_path, capsys):
    out = tmp_path / "out"
    assert main(_args(runs, out, "oracle_S", "--t", "5,7", "--dry-run")) == 0
    printed = capsys.readouterr().out
    assert "t=5 n=5" in printed and "t=7 n=7" in printed and "nothing written" in printed
    assert not out.exists()


def test_the_default_iterations_and_the_method_spellings():
    args = acq_replay._build_parser().parse_args(_args(Path("r"), Path("o"), "additive/amplitude"))
    assert args.t == REPLAY_T == (20, 40, 100, 199)
    for method in [*("/".join(cell) for cell in CELLS), "dsp_map", "oracle_S"]:
        acq_replay._build_parser().parse_args(_args(Path("r"), Path("o"), method))
