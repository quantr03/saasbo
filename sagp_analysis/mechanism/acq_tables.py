"""The Tier B tables: what the acquisition optimizer did per coordinate group, from the replay records.

    python acq_tables.py --replays R --runs RUNS --repo P --out O [--subset]

reads the records that `experiments/acq_replay.py` wrote, `R/<family>/<method>/seed##/t###.npz` and
`acq_replay.csv`, and beside them the replayed runs of `RUNS`, for the coordinate groups and the
relevance. It writes into `O/tables/`: `acq_per_replay`, `acq_by_group`, `acq_by_group_reproduced`,
`acq_missing`, `crosschecks_acq` and `notes_acq`. The Tier A tables of `O` stay as they are. The analyses are
exploratory, outside the preregistered SQ1 to SQ3, and `NOTES` says how far each table can be read.

The replays and the runs are only read. Every run of the campaign that `RUNS` holds is expected to have a
replay at each t of `REPLAY_T`, except where the run's fit raised. A (run, t) without a complete row and its
npz is a row of `acq_missing`, also where the run has no replay directory, and fails the check
`replays_found`. `--subset`, for a smoke run of the replays, leaves that check unjudged. A record made from
a run of another configuration is refused, and so is a run that `common.load_run` refuses.

`QUANTITIES` are one number per replay and coordinate group, of which "pair" means a (restart,
coordinate) pair of the group:

- `displacement`: the mean over the pairs of |end - start|;
- `share_moved`: the share of pairs with |end - start| > 1e-6;
- `share_moved_to_bound`: the share of pairs that end at exactly 0 or 1 and did not start there;
- `grad_start`, `grad_end`: the median over the coordinates of the mean over the restarts of the absolute
  gradient, at the starts and at the ends;
- `grad_stored`: the median over the coordinates of the absolute gradient at the stored query;
- `top_draw_share`: the median over the coordinates of the largest draw's share of the summed absolute
  contributions of the draws to that gradient, over the coordinates where the sum is not 0;
- `outward_at_bound`: of the `n_at_bound` coordinates that the stored query has at exactly 0 or 1, the
  share whose gradient points out of the box; NaN if there is none.

`SCALARS` are one number per replay, and stand under the group `all`: `spearman_grad_relevance`, the rank
correlation over the D coordinates of the absolute gradient at the stored query with `native_median` of
`coords.csv` at t; `nit_mean`, L-BFGS-B's iterations averaged over the restarts; the share of the starts,
and whether the winner, came from each part of the candidate pool; `reproduced` and `reproduced_any`; and
`share_fits_ok`, whether the fit passed the convergence check.

At `t = all` a run gives the mean over its replayed t, without those where the quantity is NaN. Medians
and intervals are over seeds (`common.seed_interval`).
"""
from __future__ import annotations

import argparse
import itertools
import math
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import common  # noqa: E402
import hyper  # noqa: E402
import tier_a  # noqa: E402

# Of `experiments/acq_replay.py`, copied because importing that module loads jax and torch.
REPLAY_T = (20, 40, 100, 199)
TOL = 1e-6  # a coordinate moved, or a restart missed the stored query, by more than this
KINDS = ("sobol", "perturb_all", "raasp")
ARRAYS = ("pool_kind", "start_idx", "start_X", "end_X", "nit", "x_stored", "reproduced", "grad_start",
          "grad_end", "grad_stored", "grad_stored_by_draw", "ei_weight", "n_pools", "config_hash")

QUANTITIES = ("displacement", "share_moved", "share_moved_to_bound", "grad_start", "grad_end",
              "grad_stored", "top_draw_share", "outward_at_bound", "n_at_bound")
SCALARS = ("spearman_grad_relevance", "nit_mean", *(f"winner_{kind}" for kind in KINDS),
           *(f"start_{kind}" for kind in KINDS), "reproduced", "reproduced_any", "share_fits_ok")
PER_REPLAY = ("family", "method", "seed", "t", "spearman_grad_relevance", "nit_mean", "nit_max",
              "winner_kind", *(f"start_{kind}" for kind in KINDS), "reproduced", "reproduced_any",
              "n_pools", "acq_value_diff", "wall_s", "device", "source_device", "code_commit", "share_fits_ok")
BY = ("family", "method", "t", "group")
NO_DIRECTORY = "no replay directory"

_REPLAY = ("A replay re-runs the acquisition optimizer on the draws the loop used, not a posterior. Its "
           "pool, starts and ends are one draw of the optimizer's randomness, and speak of the stored query "
           "itself only where reproduced is 1.")
_GRADIENT = "The gradients at the stored query need no replay: they follow from the data and the draws."
_ORACLE = ("The model of oracle_S has only the active coordinates, so off them its gradient and its "
           "relevance are 0 and its rank correlation is high by construction.")
NOTES = {
    "acq_per_replay": f"Exploratory. One row per replayed iteration. {_REPLAY} reproduced_any says that "
                      f"some restart ended at the stored query, not that it was the one returned. {_ORACLE} "
                      "code_commit is that of the replay, and may differ between rows if the array was resumed.",
    "acq_by_group": "Exploratory. What the acquisition optimizer did per coordinate group; at t = all, the "
                    f"mean over a run's replayed iterations. {_REPLAY} {_GRADIENT} {_ORACLE} The rows of "
                    "model_active and model_inactive depend on the same draws, through p_active.",
    "acq_by_group_reproduced": "Exploratory. The table acq_by_group again, over the replays that returned "
                               f"the stored query; n_seeds counts the runs with one. At t = all each run "
                               "averages its own reproduced t, so two methods may average different t. "
                               f"{_REPLAY}",
    "acq_missing": "Exploratory analyses: the iterations that should have a replay and have no record, by "
                   "run, so that the replays can be resubmitted.",
    "crosschecks_acq": "Checks of the exploratory replay tables against facts known in advance; passed is "
                       "empty where a check does not apply.",
}


# --- one replay ---


def _median(values: np.ndarray) -> float:
    """The median of the values that are not NaN; NaN if there is none."""
    values = values[~np.isnan(values)]
    return float(np.median(values)) if len(values) else math.nan


def group_quantities(arrays: dict[str, np.ndarray], group: np.ndarray) -> dict[str, float]:
    """`QUANTITIES` of one replay on the coordinates of the mask `group` (D,), which is not empty."""
    start, end = arrays["start_X"][:, group], arrays["end_X"][:, group]
    onto_bound = ((end == 0.0) | (end == 1.0)) & (end != start)
    gradient, x = arrays["grad_stored"][group], arrays["x_stored"][group]
    parts = np.abs(arrays["ei_weight"][:, None] * arrays["grad_stored_by_draw"][:, group])
    total = parts.sum(axis=0)
    top_share = np.divide(parts.max(axis=0), total, out=np.full(len(total), np.nan), where=total > 0)
    n_at_bound = int(((x == 0.0) | (x == 1.0)).sum())
    n_outward = int((((x == 0.0) & (gradient < 0)) | ((x == 1.0) & (gradient > 0))).sum())
    return {
        "displacement": float(np.abs(end - start).mean()),
        "share_moved": float((np.abs(end - start) > TOL).mean()),
        "share_moved_to_bound": float(onto_bound.mean()),
        "grad_start": float(np.median(np.abs(arrays["grad_start"][:, group]).mean(axis=0))),
        "grad_end": float(np.median(np.abs(arrays["grad_end"][:, group]).mean(axis=0))),
        "grad_stored": float(np.median(np.abs(gradient))),
        "top_draw_share": _median(top_share),
        "outward_at_bound": n_outward / n_at_bound if n_at_bound else math.nan,
        "n_at_bound": n_at_bound,
    }


def _ranks(values: np.ndarray) -> np.ndarray:
    """Ranks from 1, equal values sharing the mean of theirs."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def spearman(gradient: np.ndarray, relevance: np.ndarray | None) -> float:
    """The rank correlation of the two; NaN unless `relevance` has one value per coordinate, and where
    either is constant."""
    if relevance is None or relevance.shape != gradient.shape:
        return math.nan
    a, b = _ranks(gradient), _ranks(relevance)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return math.nan
    return float(np.corrcoef(a, b)[0, 1])


def reproduced_any(arrays: dict[str, np.ndarray]) -> bool:
    """Whether some restart ended at the stored query, to `TOL` in every coordinate (ruling R33)."""
    return bool((np.abs(arrays["end_X"] - arrays["x_stored"]) <= TOL).all(axis=1).any())


def replay_scalars(
    arrays: dict[str, np.ndarray], row: dict[str, str], relevance: np.ndarray | None
) -> dict:
    """What a replay gives once, whatever the group: the columns of `PER_REPLAY` and `SCALARS` that need
    only its record. `row` is its row of `acq_replay.csv`."""
    kinds = arrays["pool_kind"][arrays["start_idx"]]
    return {
        "spearman_grad_relevance": spearman(np.abs(arrays["grad_stored"]), relevance),
        "nit_mean": float(arrays["nit"].mean()), "nit_max": int(arrays["nit"].max()),
        "winner_kind": row["winner_kind"],
        **{f"winner_{kind}": int(row["winner_kind"] == kind) for kind in KINDS},
        **{f"start_{kind}": float((kinds == kind).mean()) for kind in KINDS},
        "reproduced": int(arrays["reproduced"]), "reproduced_any": int(reproduced_any(arrays)),
        "n_pools": int(arrays["n_pools"]), "acq_value_diff": float(row["acq_value_diff"]),
        "wall_s": float(row["wall_s"]), "device": row["device"], "source_device": row["source_device"],
        "code_commit": row["code_commit"],
    }


# --- one run ---


def read_records(replay_dir: Path, run: common.Run) -> Iterator[tuple[int, dict, dict]]:
    """t, the row of `acq_replay.csv` and the arrays of each replay of `run`, by the file's order.

    A torn row, and one without its npz, are no record. `ValueError` if a record names another
    configuration than the run's.
    """
    with np.load(run.dir / "checkpoint.npz") as data:
        expected = str(data["config_hash"])
    table = replay_dir / "acq_replay.csv"
    for row in tier_a._read_table(table) if table.exists() else []:
        path = replay_dir / f"t{int(row['t']):03d}.npz"
        if None in row or None in row.values() or not path.exists():
            continue
        with np.load(path) as data:
            arrays = {name: data[name] for name in ARRAYS}
        for found in (row["config_hash"], str(arrays["config_hash"])):
            if found != expected:
                raise ValueError(f"{path} was replayed on a run with config_hash {found}, and {run.dir} "
                                 f"has {expected}")
        yield int(row["t"]), row, arrays


def native_medians(run: common.Run) -> dict[int, np.ndarray]:
    """`coords.csv`'s `native_median` by t, one value per row the file has for that t."""
    path = run.dir / "coords.csv"
    by_t: dict[int, dict[int, float]] = {}
    for row in tier_a._read_table(path) if path.exists() else []:
        by_t.setdefault(int(row["t"]), {})[int(row["i"])] = float(row["native_median"])
    return {t: np.array([values[i] for i in sorted(values)]) for t, values in by_t.items()}


def fit_raised(run: common.Run, t: int) -> bool:
    """Whether t has no draws because its fit raised, which is when `experiments/acq_replay.py` skips it."""
    row = run.rows[t - run.n_init]
    return (not (run.dir / "samples" / f"t{t:03d}.npz").exists() and row["status"] == "excluded"
            and row["reason"].startswith("exception:") and math.isnan(float(row["acq_wall_s"])))


def run_rows(
    run: common.Run, replay_dir: Path, groups: dict[str, np.ndarray]
) -> tuple[list[dict], list[dict], list[dict]]:
    """The rows of one run's replays: one per replay, one per replay and group, and one per replay with
    what the cross-checks judge. `groups` are the objective's own; the model's are added per t."""
    per_replay, per_group, errors = [], [], []
    relevance = native_medians(run)
    for t, row, arrays in read_records(replay_dir, run):
        identity = {"family": run.family, "method": run.method, "seed": run.seed, "t": t}
        per_replay.append({**identity, **replay_scalars(arrays, row, relevance.get(t)),
                           "share_fits_ok": float(run.rows[t - run.n_init]["status"] == "ok")})
        model = common.model_active(run, t)
        masks = groups if model is None else {**groups, "model_active": model, "model_inactive": ~model}
        per_group += [{**identity, "group": name, **group_quantities(arrays, mask)}
                      for name, mask in masks.items() if mask.any()]
        gradient = arrays["grad_stored"]
        summed = arrays["ei_weight"] @ arrays["grad_stored_by_draw"]
        errors.append({
            "where": f"{run.family}/{run.method}/seed{run.seed:02d}/t{t}", "method": run.method,
            "same_device": row["device"] == row["source_device"],
            "logged": float(row["logged_acq_value"]), "diff": float(row["acq_value_diff"]),
            "identity": float(np.abs(gradient - summed).max() / max(1e-12, np.abs(gradient).max())),
            "off_S": float(np.abs(gradient[groups["inactive"]]).max(initial=0.0))})
    return per_replay, per_group, errors


# --- the tables ---


def by_group(per_replay: list[dict], per_group: list[dict]) -> list[dict]:
    """Both kinds of rows reduced over seeds, per t and at `t = all`."""
    def summarize(rows: list[dict], quantities: tuple[str, ...]) -> list[dict]:
        return hyper.summarize([*rows, *({**row, "t": "all"} for row in rows)], BY, quantities)
    return [*summarize(per_group, QUANTITIES),
            *summarize([{**row, "group": "all"} for row in per_replay], SCALARS)]


def _largest(check: str, scope: str, errors: dict[str, float], tolerance: float, note: str) -> dict:
    """The check that no replay's error exceeds the tolerance; NaN fails it."""
    if not errors:
        return tier_a._check(check, scope, "", 0, tolerance, None, f"no such replay; {note}")
    values = np.array(list(errors.values()))
    worst = int(np.argmax(values))  # the first NaN, if there is one
    return tier_a._check(check, scope, float(values[worst]), 0, tolerance,
                         tier_a._within(values[worst], 0, tolerance),
                         f"largest over {len(values)} replays, at {list(errors)[worst]}; {note}")


def acq_value_checks(errors: list[dict]) -> list[dict]:
    """The acquisition value at the stored query against the one the loop logged."""
    table = []
    for scope, same, tolerance in (("same device", True, 1e-6), ("another device", False, 1e-4)):
        own = [row for row in errors if row["same_device"] == same]
        logged = [row for row in own if math.isfinite(row["logged"])]
        table.append(_largest(
            "acq_value_matches_log", scope,
            {row["where"]: abs(row["diff"]) / max(1.0, abs(row["logged"])) for row in logged}, tolerance,
            "difference relative to max(1, |logged value|); "
            f"{len(own) - len(logged)} replays without a finite logged value left out"))
    return table


def found_check(found: int, expected: int, missing: list[dict], *, n_raised: int, subset: bool) -> dict:
    """The replays found of those expected from every run of the campaign, replayed or not.

    `missing` holds the rows of `acq_missing`. With `subset` the row is not judged, since fewer replays
    were asked for than the campaign has.
    """
    names = [f"{row['family']}/{row['method']}/seed{row['seed']:02d}/t{row['t']}" for row in missing]
    without = {(row["family"], row["method"], row["seed"]) for row in missing
               if row["reason"] == NO_DIRECTORY}
    note = f"{n_raised} t not expected, as the run's fit raised"
    if missing:
        note += (f"; {len(missing)} missing, all in acq_missing.csv, the first: {' '.join(names[:10])}; "
                 f"{len(without)} runs without a replay directory")
    if subset:
        note = f"a subset was asked for, so not judged; {note}"
    return tier_a._check("replays_found", "all", found, expected, 0,
                         None if subset else found == expected, note)


def run_acq_tables(
    replays: Path, runs: Path, out: Path, repo: Path, *,
    subset: bool = False, labels: tier_a.Labels = common.labels_for, ts: tuple[int, ...] = REPLAY_T,
) -> None:
    """Write the tables of every replay found. `ts` are the iterations a run is expected to have, and
    `subset` says that not all of them were asked for."""
    common.guard_out(out, runs, replays)
    per_replay, per_group, errors = [], [], []
    n_expected, n_raised, missing = 0, 0, []
    for family, method, seed in itertools.product(
            common.FAMILIES, tier_a.MODEL_METHODS, range(tier_a.N_SEEDS)):
        name = Path(family, method, f"seed{seed:02d}")
        replay_dir, replayed = Path(replays) / name, (Path(replays) / name).is_dir()
        if not replayed and not (Path(runs) / name).is_dir():
            continue
        run = common.load_run(Path(runs) / name)
        found = set()
        if replayed:
            x_star, pairs = labels(run, repo)
            rows = run_rows(run, replay_dir, common.coordinate_groups(run, x_star, pairs=pairs))
            for table, own in zip((per_replay, per_group, errors), rows):
                table += own
            found = {row["t"] for row in rows[0]}
        raised = {t for t in ts if fit_raised(run, t)}
        n_raised += len(raised)
        n_expected += len(ts) - len(raised)
        missing += [{"family": family, "method": method, "seed": seed, "t": t,
                     "reason": "no record" if replayed else NO_DIRECTORY}
                    for t in ts if t not in found | raised]
    if not per_replay:
        raise FileNotFoundError(f"no replay record under {replays}")

    reproduced = {(row["family"], row["method"], row["seed"], row["t"])
                  for row in per_replay if row["reproduced"]}
    def kept(rows: list[dict]) -> list[dict]:
        return [row for row in rows
                if (row["family"], row["method"], row["seed"], row["t"]) in reproduced]

    tables = {
        "acq_per_replay": [{column: row[column] for column in PER_REPLAY} for row in per_replay],
        "acq_by_group": by_group(per_replay, per_group),
        "acq_by_group_reproduced": by_group(kept(per_replay), kept(per_group)),
        "acq_missing": missing,
        "crosschecks_acq": [
            *acq_value_checks(errors),
            found_check(sum(row["t"] in ts for row in per_replay), n_expected, missing,
                        n_raised=n_raised, subset=subset),
            _largest("gradient_identity", "all", {row["where"]: row["identity"] for row in errors}, 1e-8,
                     "the draws' weighted gradients against their sum, relative to the largest gradient"),
            _largest("oracle_gradient_zero_off_S", "oracle_S",
                     {row["where"]: row["off_S"] for row in errors if row["method"] == "oracle_S"}, 0,
                     "absolute gradient at the stored query outside S")],
    }
    tables["notes_acq"] = [{"table": name, "note": NOTES[name]} for name in tables if tables[name]]
    for name, rows in tables.items():
        tier_a.write_table(Path(out) / "tables" / f"{name}.csv", rows)
    print(f"{len(per_replay)} replays, {n_expected} expected; {len(missing)} (run, t) without a record, "
          f"{n_raised} without draws", flush=True)


def main(
    argv: list[str] | None = None, *, labels: tier_a.Labels = common.labels_for,
    ts: tuple[int, ...] = REPLAY_T,
) -> int:
    parser = argparse.ArgumentParser(description="The exploratory tables of the acquisition replays.")
    parser.add_argument("--replays", type=Path, required=True, help="the root of the replay records")
    parser.add_argument("--runs", type=Path, required=True, help="the root of the replayed runs")
    parser.add_argument("--repo", type=Path, required=True, help="the repository root")
    parser.add_argument("--out", type=Path, required=True, help="the output directory, given tables/")
    parser.add_argument("--subset", action="store_true",
                        help="fewer replays than the campaign's were asked for: do not judge their number")
    args = parser.parse_args(argv)
    run_acq_tables(args.replays, args.runs, args.out, args.repo, subset=args.subset, labels=labels, ts=ts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
