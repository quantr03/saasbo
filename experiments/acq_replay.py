"""experiments.acq_replay: re-run the acquisition optimizer on the draws a stored run used at t.

Exploratory (Tier B of the mechanism analyses): outside the preregistered questions SQ1 to SQ3.

A stored BO run keeps the data of its iteration t, the hyperparameter draws the loop used there and
the seed everything else follows from. `rebuild` turns the first two back into the loop's model,
and `replay_acquisition` calls the loop's own proposer on it, `propose_for(cfg)` -- which is
`sagp.bo.propose_ei` at the run's own sizes, not a copy of it -- inside `recording()`: wrappers on
four of BoTorch's functions that call the originals unchanged and keep what goes in and out. What
is kept says what the optimizer does per coordinate: the candidate pool and which part of it each
candidate came from, the starts, where L-BFGS-B took them, and the gradient of the acquisition
value at the starts, at the ends and at the query the run stored. One code path serves every
method with a model: the cells, `dsp_map` and `oracle_S`.

What is recorded is of two kinds. The value and the gradient at a point are functions of the data
and the draws alone, so at the stored query they are the run's own up to rounding, and the logged
`acq_value` checks it. The pool, the starts and the ends are one realization of the optimizer's
randomness. The Sobol half of the pool is drawn on the CPU and is the run's own; the candidates
around the best points are drawn on the model's device, so a replay on another kind of device
draws them afresh from the same law, and only where `reproduced` is true does a statement about
the pool hold for the stored query itself. "The draws the loop used" are 16 states of a chain
that often failed its convergence check: nothing here is a statement about the posterior.

    python -m experiments.acq_replay --runs runs/ --out runs_mech/acq_replay/ --family aligned10 \
        --seed 3 --method additive/amplitude [--t 20,40,100,199] [--dry-run]
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import time
import traceback
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import botorch.optim.initializers
import botorch.optim.optimize
import gpytorch
import jax
import numpy as np
import torch
from botorch.acquisition.analytic import (
    LogExpectedImprovement, _log_ei_helper, _scaled_improvement,
)

from experiments.replay import (
    Source, _ints, _keep_rows, _read_csv, _run_dir, _stored_run, dataset_at, load_source,
)
from experiments.run_bo import METHODS, propose_for
from experiments.runlog import RunConfig, _git_provenance
from sagp.bo import IterRNG, iteration_rngs
from sagp.gp import FittedGP, torch_device


# The iterations replayed: the first BO iteration, two on the way, and the last.
REPLAY_T: tuple[int, ...] = (20, 40, 100, 199)
# The replayed winner is the stored query when no coordinate differs by more than this.
REPRODUCED_TOL = 1e-6
# Every method that has a model to rebuild.
_MODEL_METHODS: tuple[str, ...] = tuple(method for method in METHODS if method != "sobol")
# The parts of the candidate pool, as `pool_kind` spells them: BoTorch's raw Sobol points, its
# perturbations of the best points in every coordinate, and those in a random subset (from D = 20).
_POOL_KINDS: tuple[str, ...] = ("sobol", "perturb_all", "raasp")
_FIELDS: tuple[str, ...] = (
    "t", "n", "method", "family", "seed", "device", "source_device", "reproduced", "max_abs_diff",
    "val_stored", "logged_acq_value", "acq_value_diff", "winner_kind",
    *(f"n_{kind}" for kind in _POOL_KINDS), *(f"nit_{i}" for i in range(5)), "wall_s",
    "config_hash", "code_commit",
)


# --- the loop's model ---


def rebuild(source: Source, t: int) -> tuple[FittedGP, float]:
    """The model iteration t of a stored run queried with, and the incumbent it improved on.

    The data are `dataset_at`'s, with its refusals, and the draws are the float arrays of
    `samples/t###.npz` (the file's other keys describe the fit). `FittedGP.from_draws` builds on
    torch's default device, so it runs under `torch_device()`: the model is then where `sagp.gp.fit`
    builds one, on the GPU when JAX runs on one. A cell's model is the loop's to the bit on the
    same device; a MAP reference's is the same GP in the cells' model class, where the loop queried
    with the `SingleTaskGP` it had fitted, and agrees with it up to rounding. A t without stored
    draws is a `FileNotFoundError`.
    """
    X, z, _, _ = dataset_at(source, t)
    with np.load(_draws_path(source, t), allow_pickle=False) as data:
        samples = {
            name: data[name] for name in data.files
            if np.issubdtype(data[name].dtype, np.floating)
        }
    method = source.cfg.method
    with torch_device():
        fitted = FittedGP.from_draws(
            tuple(method.split("/")) if "/" in method else method, X, z, samples,
            fixed_noise=source.cfg.fixed_noise,
            active=np.asarray(source.manifest["objective"]["S"]) if method == "oracle_S" else None,
        )
    return fitted, float(np.max(z))


def _draws_path(source: Source, t: int) -> Path:
    return source.dir / "samples" / f"t{t:03d}.npz"


def _fit_raised(source: Source, t: int) -> bool:
    """Whether iteration t had no model, its fit having raised twice, by row t of the run.

    `sagp.bo.run_bo` then logs status "excluded", a reason "exception: <type>: <message>" and no
    acquisition time, and the run directory gets no draws for t. A proposer that raised leaves the
    same status and form of reason, but its fit's draws are stored and its time is logged.
    """
    row = source.rows[t]
    return (
        row["status"] == "excluded"
        and row["reason"].startswith("exception:")
        and math.isnan(float(row["acq_wall_s"]))
    )


def _stored_query(source: Source, t: int) -> np.ndarray:
    """X[t], the point iteration t chose; refused unless row t, whose `acq_value` it is compared
    with, records the same point (`dataset_at` checks the points before t only)."""
    x = source.checkpoint["X"][t]
    if [float(source.rows[t][f"x_{i}"]) for i in range(len(x))] != x.tolist():
        raise ValueError(
            f"{source.dir}: row t={t} records another point than the checkpoint's X[{t}]"
        )
    return x


def log_ei_by_draw(fitted: FittedGP, x: torch.Tensor, best_f: float) -> torch.Tensor:
    """(L,): the log expected improvement at `x` (D,) under each retained draw, differentiable.

    What `LogExpectedImprovement` averages over the draws, by BoTorch's own arithmetic (its floor
    on the variance included): logsumexp of this less log L is the value `propose_ei` maximizes.
    """
    acq = LogExpectedImprovement(model=fitted.model, best_f=best_f)
    mean, sigma = acq._mean_and_sigma(x[None, None, :])
    u = _scaled_improvement(mean, sigma, acq.best_f, acq.maximize)
    return (_log_ei_helper(u) + sigma.log()).reshape(-1)


# --- the recording ---


@dataclass
class Record:
    """What one `optimize_acqf` call did, as numpy arrays on the host.

    BoTorch may draw a pool more than once -- when every candidate has the same value, and once
    more when L-BFGS-B warned -- and what it returns comes from the last, so each new pool
    replaces the one before it and drops the restarts that ran from it. `n_pools` counts them.
    """

    n_pools: int = 0
    perturb_all: np.ndarray | None = None  # rows of `sample_truncated_normal_perturbations`
    raasp: np.ndarray | None = None  # rows of `sample_perturbed_subset_dims`; None below D = 20
    pool_X: np.ndarray | None = None  # (m, D), in the order `initialize_q_batch` saw it
    pool_val: np.ndarray | None = None  # (m,)
    chosen_X: np.ndarray | None = None  # the rows `initialize_q_batch` returned
    acq: Callable[[torch.Tensor], torch.Tensor] | None = None  # the function maximized
    # One entry per `gen_candidates_scipy` call, which is one restart at `batch_limit` = 1.
    starts: list[np.ndarray] = field(default_factory=list)
    ends: list[np.ndarray] = field(default_factory=list)
    end_vals: list[float] = field(default_factory=list)
    nits: list[int] = field(default_factory=list)


def _host(tensor: torch.Tensor) -> np.ndarray:
    """A copy on the host; the tensor itself is left as it is."""
    return tensor.detach().cpu().numpy().copy()


@contextmanager
def recording() -> Iterator[Record]:
    """Record every `optimize_acqf(q=1)` step made in the body, changing none of them.

    Each wrapper calls the original with the arguments it was given and returns what that
    returned; none draws a random number. The one addition is scipy's `callback`, which only
    counts: L-BFGS-B calls it once per iteration. Each name is patched in the module that looks it
    up -- `gen_batch_initial_conditions` finds the samplers and `initialize_q_batch` among
    `botorch.optim.initializers`' globals, `optimize_acqf` finds `gen_candidates_scipy` among its
    own module's -- so the truncated-normal draw *inside* `sample_perturbed_subset_dims`, looked up
    in `botorch.utils.sampling`, is not taken for a pool part. The originals are put back on exit,
    also when the body raises.
    """
    initializers, optimize = botorch.optim.initializers, botorch.optim.optimize
    record = Record()
    originals = {
        (module, name): getattr(module, name)
        for module, name in (
            (initializers, "sample_truncated_normal_perturbations"),
            (initializers, "sample_perturbed_subset_dims"),
            (initializers, "initialize_q_batch"),
            (optimize, "gen_candidates_scipy"),
        )
    }
    perturb_all, raasp, initialize, generate = originals.values()

    def record_perturb_all(*args, **kwargs):
        rows = perturb_all(*args, **kwargs)
        # The first sampler of a pool: whatever the second one gave an earlier pool is not its own.
        record.perturb_all, record.raasp = _host(rows), None
        return rows

    def record_raasp(*args, **kwargs):
        rows = raasp(*args, **kwargs)
        record.raasp = _host(rows)
        return rows

    def record_pool(X, acq_vals, *args, **kwargs):
        chosen = initialize(X, acq_vals, *args, **kwargs)
        record.n_pools += 1
        record.pool_X, record.pool_val = _host(X.squeeze(1)), _host(acq_vals)
        record.chosen_X = _host(chosen[0].squeeze(1))
        record.starts, record.ends, record.end_vals, record.nits = [], [], [], []
        return chosen

    def record_restart(initial_conditions, acquisition_function, *args, options=None, **kwargs):
        iterations = 0

        def count(xk):
            nonlocal iterations
            iterations += 1

        start = _host(initial_conditions)
        end, value = generate(
            initial_conditions, acquisition_function, *args,
            options={**(options or {}), "callback": count}, **kwargs,
        )
        record.acq = acquisition_function
        record.starts.append(start.reshape(-1))
        record.ends.append(_host(end).reshape(-1))
        record.end_vals.append(float(value))
        record.nits.append(iterations)
        return end, value

    wrappers = (record_perturb_all, record_raasp, record_pool, record_restart)
    try:
        for (module, name), wrapper in zip(originals, wrappers):
            setattr(module, name, wrapper)
        yield record
    finally:
        for (module, name), original in originals.items():
            setattr(module, name, original)


# --- one replay ---


def replay_acquisition(
    fitted: FittedGP, best_f: float, rngs: IterRNG, cfg: RunConfig, x_stored: np.ndarray
) -> dict[str, np.ndarray]:
    """The loop's acquisition step on `fitted`, recorded, with the gradients that explain it.

    The step is `propose_for(cfg)`, the proposer the run `cfg` describes was given. Returned, with
    m the pool's size, R the restarts and L the draws:

    - `pool_X` (m, D), `pool_val` (m,), `pool_kind` (m,) in {sobol, perturb_all, raasp}: a row is
      of a kind when it equals, bit for bit, a row that kind's sampler returned; the rest is sobol;
    - `start_idx` (R,) into the pool, `start_X`, `end_X` (R, D), `end_val`, `nit` (R,): the
      restarts, `nit` being L-BFGS-B's iterations;
    - `winner` (the restart returned), `x_replay` (D,), `x_stored` (D,), `max_abs_diff` between the
      two over the coordinates and `reproduced`, whether it is at most `REPRODUCED_TOL`. Restarts
      that end apart only in coordinates the model is flat in tie up to rounding, so a model equal
      to the loop's up to rounding can return another of them than the run did (`oracle_S` above
      all, flat off S): the stored query is then a row of `end_X` but `reproduced` is false;
    - `grad_start`, `grad_end` (R, D), `grad_stored` (D,): the gradient in x, on the unit cube, of
      the value maximized -- the log of the EI averaged over the draws -- at the starts, the ends
      and `x_stored`; `val_stored`, that value at `x_stored`;
    - `grad_stored_by_draw` (L, D), the gradient of each draw's own log EI at `x_stored`, and
      `ei_weight` (L,), each draw's share of the averaged EI there: weighted by the shares, the
      draws' gradients sum to `grad_stored`;
    - `n_pools`: how many pools BoTorch drew; everything above is of the last (`Record`).

    Refused at another `batch_limit` than 1, where one scipy call runs several restarts and their
    iterations cannot be counted apart.
    """
    if cfg.batch_limit != 1:
        raise ValueError(f"batch_limit={cfg.batch_limit}: a replay records restarts one at a time")
    # propose_ei ignores t, but iteration t is the one that fitted t points.
    with recording() as record:
        x_replay, _ = propose_for(cfg)(fitted, best_f, rngs, fitted.X_train.shape[0])

    pool_rows = [row.tobytes() for row in record.pool_X]
    kinds = np.full(len(pool_rows), "sobol", dtype="<U11")
    for kind, rows in (("perturb_all", record.perturb_all), ("raasp", record.raasp)):
        if rows is not None:
            members = {row.tobytes() for row in rows}
            kinds[[row in members for row in pool_rows]] = kind
    end_X = np.stack(record.ends)
    max_abs_diff = float(np.max(np.abs(x_replay - x_stored)))

    def gradient(x: np.ndarray) -> tuple[float, np.ndarray]:
        point = torch.as_tensor(x, device=fitted.device).clone().requires_grad_(True)
        value = record.acq(point[None, None, :]).sum()
        return float(value.detach()), _host(torch.autograd.grad(value, point)[0])

    with gpytorch.settings.cholesky_max_tries(9):  # as propose_ei evaluates it
        grad_start = np.stack([gradient(x)[1] for x in record.starts])
        grad_end = np.stack([gradient(x)[1] for x in record.ends])
        val_stored, grad_stored = gradient(x_stored)
        point = torch.as_tensor(x_stored, device=fitted.device).clone().requires_grad_(True)
        by_draw = log_ei_by_draw(fitted, point, best_f)
        grad_by_draw = np.stack([
            _host(torch.autograd.grad(value, point, retain_graph=True)[0]) for value in by_draw
        ])

    return {
        "pool_X": record.pool_X,
        "pool_val": record.pool_val,
        "pool_kind": kinds,
        "start_idx": np.array([pool_rows.index(row.tobytes()) for row in record.chosen_X]),
        "start_X": np.stack(record.starts),
        "end_X": end_X,
        "end_val": np.array(record.end_vals),
        "nit": np.array(record.nits),
        # The first restart to end at the returned point.
        "winner": np.flatnonzero((end_X == x_replay).all(axis=1))[0],
        "x_replay": x_replay,
        "x_stored": np.asarray(x_stored),
        "reproduced": np.bool_(max_abs_diff <= REPRODUCED_TOL),
        "max_abs_diff": np.float64(max_abs_diff),
        "grad_start": grad_start,
        "grad_end": grad_end,
        "grad_stored": grad_stored,
        "grad_stored_by_draw": grad_by_draw,
        "ei_weight": _host(torch.softmax(by_draw, dim=0)),
        "val_stored": np.float64(val_stored),
        "n_pools": np.int64(record.n_pools),
    }


# --- a stored run ---


def run_acq_replay(
    runs: str | os.PathLike[str],
    out: str | os.PathLike[str],
    *,
    family: str,
    seed: int,
    method: str,
    ts: Iterable[int] = REPLAY_T,
    dry_run: bool = False,
) -> Path:
    """Replay the acquisition step of the stored run at every t of `ts`; returns the directory.

    The run is `<runs>/<family>/<method>/seed##`, only read, and `out` may not lie in `runs`. All
    of it is checked before anything is written: `load_source`, `dataset_at` at every t, and the
    stored query against its row. The replay directory, `<out>/<family>/<method>/seed##`, gets
    `t###.npz` (`replay_acquisition`'s arrays) and then, last, the t's row of `acq_replay.csv`
    (`_FIELDS`), so a t with a complete row and its npz is done and is skipped, and any other is
    redone. In a row, `device` is this process's and `source_device` that of the session that ran
    iteration t; `logged_acq_value` is the run's own `acq_value`, reported beside `val_stored`
    and their difference but not judged; `wall_s` is the whole t, from the rebuild to the npz.

    `config_hash` names the source run -- it is in the npz too -- and `code_commit` the checkout
    that replayed it, "unknown" without git. The replay directory's path names no configuration,
    so a complete row under another `config_hash` is refused with a `ValueError`.

    A t without a draws file is skipped, with a line in the log and no row, only when the run's own
    row says that its fit raised (`_fit_raised`), whatever the method: the loop then queried at
    random and there is no model to replay. On any other row the draws were stored and are gone,
    and the t fails. A t that fails does not stop the others; its traceback is printed, and the
    call ends in a `RuntimeError` naming every failed t. `dry_run` makes every check, prints each
    t's state and writes nothing, and ends in the same error when a t's draws are missing.
    """
    if method not in _MODEL_METHODS:
        raise ValueError(f"{method!r} has no model to replay: expected one of {_MODEL_METHODS}")
    runs_root, out_root = Path(runs).resolve(), Path(out).resolve()
    if out_root == runs_root or runs_root in out_root.parents:
        raise ValueError(f"--out {out} lies in --runs {runs}: the stored runs are only read")
    source = load_source(_run_dir(runs, family, method, seed))
    if (source.cfg.family, source.cfg.seed, source.cfg.method) != (family, seed, method):
        raise ValueError(
            f"{source.dir}/manifest.json names family={source.cfg.family}, "
            f"seed={source.cfg.seed}, method={source.cfg.method}, not the run its path does"
        )
    ts = sorted(set(ts))
    for t in ts:
        dataset_at(source, t)
        _stored_query(source, t)
    devices = _stored_run(source.dir, set(ts))["devices"]

    replay_dir = _run_dir(out, family, method, seed)
    table = replay_dir / "acq_replay.csv"
    config_hash = source.manifest["config_hash"]
    rows = _read_csv(table)[1]
    for row in rows:
        if row.get("config_hash") != config_hash:
            raise ValueError(
                f"{table} holds a row t={row['t']} replayed on the run with config_hash "
                f"{row.get('config_hash')}, not on {source.dir} (config_hash {config_hash}): "
                "replay another run into another --out"
            )
    done = {
        int(row["t"]) for row in rows
        if (replay_dir / f"t{int(row['t']):03d}.npz").exists()
    }
    git = _git_provenance()
    code_commit = git["commit"][:9]
    print(f"source {source.dir} config_hash={config_hash}")
    print(f"replay {replay_dir} code_commit={code_commit} dirty={git['dirty']}")
    if not dry_run:
        replay_dir.mkdir(parents=True, exist_ok=True)
        _keep_rows(table, lambda row: int(row["t"]) in done)  # torn rows, and rows without an npz

    skipped, failed = 0, []
    for t in ts:
        if t in done:
            print(f"t={t} done before")
        elif not _draws_path(source, t).exists() and _fit_raised(source, t):
            print(f"t={t} skipped: no draws, the run's fit raised ({source.rows[t]['reason']})")
            skipped += 1
        elif dry_run:
            state = "to replay"
            if not _draws_path(source, t).exists():
                state = "fails: no stored draws, though the run's fit did not raise"
                failed.append(t)
            print(f"t={t} n={t} source_device={devices.get(t, 'unknown')}: {state}")
        else:
            try:
                _replay_one(source, t, devices.get(t, "unknown"), code_commit, replay_dir)
            except Exception:
                print(f"t={t} failed\n{traceback.format_exc()}", flush=True)
                failed.append(t)
    print(f"{skipped} t skipped for want of draws" + ("; dry run: nothing written" * dry_run))
    if failed:
        raise RuntimeError(f"{source.dir}: no replay at t={failed} (the cause is printed above)")
    return replay_dir


def _replay_one(
    source: Source, t: int, source_device: str, code_commit: str, replay_dir: Path
) -> None:
    """Rebuild, replay and record one t: the npz, then the row."""
    start = time.perf_counter()
    cfg = source.cfg
    fitted, best_f = rebuild(source, t)
    replay = replay_acquisition(
        fitted, best_f, iteration_rngs(cfg.seed, t), cfg, _stored_query(source, t)
    )
    config_hash = source.manifest["config_hash"]
    np.savez_compressed(replay_dir / f"t{t:03d}.npz", config_hash=config_hash, **replay)
    wall_s = time.perf_counter() - start

    logged = float(source.rows[t]["acq_value"])
    row = {
        "t": t,
        "n": t,
        "method": cfg.method,
        "family": cfg.family,
        "seed": cfg.seed,
        "device": jax.devices()[0].device_kind,
        "source_device": source_device,
        "reproduced": bool(replay["reproduced"]),
        "max_abs_diff": float(replay["max_abs_diff"]),
        "val_stored": float(replay["val_stored"]),
        "logged_acq_value": logged,
        "acq_value_diff": float(replay["val_stored"]) - logged,
        "winner_kind": replay["pool_kind"][replay["start_idx"][replay["winner"]]],
        **{f"n_{kind}": int(np.sum(replay["pool_kind"] == kind)) for kind in _POOL_KINDS},
        **{f"nit_{i}": int(nit) for i, nit in enumerate(replay["nit"])},
        "wall_s": wall_s,
        "config_hash": config_hash,
        "code_commit": code_commit,
    }
    table = replay_dir / "acq_replay.csv"
    new = not table.exists()
    with table.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)
    print(
        " ".join(f"{name}={row[name]}" for name in _FIELDS if name in row)
        + f" n_pools={replay['n_pools']}",
        flush=True,
    )


# --- the command line ---


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.acq_replay",
        description="Re-run the acquisition optimizer on a stored run's draws at each t and record "
        "what it does (exploratory), into <out>/<family>/<method with '/' as '-'>/seed##/, "
        "skipping the t already done.",
    )
    parser.add_argument("--runs", required=True, type=Path,
                        help="root of the stored runs (only read)")
    parser.add_argument("--out", required=True, type=Path, help="root of the replay directories")
    parser.add_argument("--family", required=True, help="objective family, e.g. aligned10")
    parser.add_argument("--seed", required=True, type=int, help="the stored run's seed")
    parser.add_argument("--method", required=True, choices=_MODEL_METHODS,
                        help="the stored run's method; sobol has no model to replay")
    parser.add_argument("--t", type=_ints, default=REPLAY_T, metavar="T,...",
                        help="iterations to replay (default 20,40,100,199)")
    parser.add_argument("--dry-run", action="store_true",
                        help="check the run and print each t's state, writing nothing; exits "
                        "non-zero if a t would fail for want of its draws")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse `argv` (or `sys.argv`) and replay one run; 0 on success, 2 on a bad argument.

    0 means every requested t has its row or was skipped as `run_acq_replay` allows. A refusal, or
    a t that failed, propagates, so a cluster log carries it and the process exits non-zero.
    """
    try:
        args = _build_parser().parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code is None else int(exc.code)
    run_acq_replay(
        args.runs, args.out, family=args.family, seed=args.seed, method=args.method, ts=args.t,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
