"""The verdict per claim of Section 4.9, and the report around it, from the tables alone.

    python report.py --out O --repo P

reads `O/tables/`, which `tier_a.py merge`, for Tier B `acq_tables.py`, for Tier C1 `kernel_dim.py merge` and
for Tier C2 `ell_profile.py` write, and writes `O/verdicts.csv`, `O/REPORT.md` and `O/summary.json`. The analyses
are exploratory and outside the preregistered questions SQ1 to SQ3; a verdict here alters no preregistered
conclusion.

The rules were fixed before any table of the stored runs was made, with one exception. AQ-act's comparator
was changed from PA to PL on 2026-12-22, after a whole-branch review found that PA's kernel is not
distance-based, which the claim's sentence requires. At that time replay records existed for one objective
and seed only (aligned3, seed 0): from smoke jobs, AA, PL, `dsp_map` and `oracle_S` at two iterations, and
from a GPU probe, AA at one to four iterations and PL at four by the time the code was changed. The smoke
records had been looked at before the change, the gradients at the stored query of AA, PL and `dsp_map`
included. The gradients at the starting points, which the rule reads, had not been tabulated for more than
that one objective, and the ratio of AA to PA could not be formed at all, PA not having been replayed. No
table of the replays over more than one objective existed. That review moved no threshold. Until it,
UD-prior was called supported because the earlier comparison exists; it reads no number and is now not
judged here.

All rules read the cell AA on the synthetic families. Unless a rule says otherwise, a family's number is
the median over its seeds, at the last iteration t = 199, and "holds" means on at least 6 of the 8
families. A claim is `supported` if all of its conditions hold, `contradicted` if one of its opposite
conditions does, and `not determined` otherwise, so also if fewer than 6 families are present. A claim
whose table is absent is `not determined` with the readout "table missing". Every other readout of a rule
ends with the smallest number of seeds behind the family numbers it used, since the rules themselves do
not ask for a number of seeds.

`verdicts.csv` has the columns `claim, expectation, readout, value, interval, verdict, table, figure,
note`. `value` is the median of the family medians and `interval` their range, which `note` repeats, or
"none" where the readout is a single number.

SC: supported if the median log10 regret on aligned10 exceeds that on aligned3 by at least 0.3
    (`size_contrast`, `difference`) and the information gain stays below 0.5 of its ceiling at every
    iteration of the grid (`infogain_by_t`, `ratio`), contradicted only if both fail. Descriptive: every
    run has D = 100, so the dependence on d was not varied, and the first part would be expected to hold for
    any method on a harder problem. The readout therefore quotes the same difference for random search and
    AA's gap to `oracle_S` on both families, which decide nothing.
HP-K: supported if the information gain stays below 0.5 of its ceiling at every iteration of the grid,
    contradicted if it exceeds 0.9 at one of them (`infogain_by_t`, `ratio`). Partial, since it covers
    D = 100 alone. Where Tier C1 has varied the dimension offline (`kernel_dim_by_D`), the readout quotes
    its numbers for AA and PL, which decide nothing. Here and in SC, a family whose table lacks an
    iteration of the grid counts neither for nor against.
HP-S: supported if more than 0.5 of a run's fits are excluded, contradicted if fewer than 0.05 are
    (`sampler_per_fit`, `excluded`).
AQ-flat: supported if the acquisition optimizer moves less than 0.10 of the inactive coordinates from
    their starting value, contradicted if more than 0.50 (`acq_by_group`, `share_moved` at `t = all`, a
    run's mean over its replayed iterations; Tier B).
AQ-act: supported if the acquisition gradient per active coordinate at the starting points is at least 2
    times that of PL, the cell whose kernel is distance-based (a Matern-5/2 of the scaled Euclidean
    distance), contradicted if at most equal to it (`acq_by_group`, `grad_start` at `t = all`; Tier B). A
    family where PL's is absent or not above 0 counts neither for nor against. The readout also quotes the
    ratio over PA, whose kernel is a product but not a function of the distance, and over `dsp_map`, and the
    readouts of both AQ claims the number over the replays that returned the stored query
    (`acq_by_group_reproduced`). These decide nothing.
UD-ell: supported if the inactive `kernel_ell` has a contraction and a Kolmogorov-Smirnov distance both
    below 0.10 and the active contraction exceeds the inactive one by at least 0.20, contradicted if the
    inactive contraction exceeds 0.30 (`contraction_by_t`, `contraction` and `ks`). A chain that stayed near
    its starting values pools to their distribution, uniform on (-2, 2) in the log, and so has a contraction
    of about 0.39 without any information from the data. The readout therefore quotes `within_sd` beside the
    prior's 1.5: a contradiction with a `within_sd` well below that is not to be read as information. It also
    quotes the contraction and `ks` on the model's own inactive set and, where Tier C2 has fitted the cells
    on Sobol designs (`lengthscale_vs_n`, `profile_flatness_summary`), its numbers for AA at n = 200. All of
    these decide nothing.
UD-prior: not judged. Its test is the existing comparison with the R2-D2 prior, which `r2d2_pointer.json`
    names and which is not repeated.
UD-samp: supported if the lengthscales have the largest finite R-hat of the three parameter groups in at
    least 0.5 of a run's fits and more than 0.5 of the fits are excluded, contradicted if they have it in
    at most 0.2 (`sampler_per_fit`, `r_hat_max_*` and `excluded`). The 0.5 is about the chance level: 100
    of the 203 monitored statistics of AA are lengthscales, 0.49. The readout states that, and how many
    fits lack a finite R-hat. This locates the group that mixes worst and does not show that undetermined
    directions cause the failure.
BD-act: supported if more than 0.10 of the active coordinates with an interior optimum are exactly at 0
    or 1, over all BO iterations, contradicted if fewer than 0.02 are (`boundary_per_run`, `share`).
    That the preference is present already in the prior is not measured.
BD-inact: contradicted if more than 0.10 of the inactive coordinates are exactly at 0 or 1, over all BO
    iterations, supported if fewer than 0.02 are (`boundary_per_run`, `share`).
BD-faces: supported if at least 0.9 of the 2|S| faces and at most 0.5 of the 2^|S| vertices of the active
    box were visited, contradicted if fewer than 0.5 of the faces or more than 0.5 of the vertices were
    (`faces_by_t`, `faces_visited` and `vertices_visited`). With |S| = 10 a run has fewer queries than
    half the vertices, so there the condition on the vertices cannot fail. With |S| of 5, 6 or 8 it fails only
    if more than 16, 32 or 128 distinct vertices are among the 180 queries, so the verdict rests mostly on
    the faces in every family but aligned3.
EXPL: supported if the observation traveling salesman distance over that of random search is below 0.8 in
    the active space and between 0.8 and 1.2 in the inactive one, contradicted if it is at least 1.0 in
    the active space or outside 0.8 to 1.2 in the inactive one (`otsd_by_t`, `ratio_to_sobol`).

Two numbers were known when the rules were written: the thesis already reports that every fit of AA is
excluded (HP-S, and one of the two conditions of UD-samp), and the laptop's copies of some runs had shown
inactive shares near 0.75 (BD-inact). For these claims the verdict restates what prompted the question on
the full set of runs.
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import operator
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import common  # noqa: E402
import sampler  # noqa: E402

AA, PA, PL = "additive-amplitude", "product-amplitude", "product-lengthscale"
DSP = "dsp_map"
LAST = common.T_GRID[-1]
NEEDED = 6  # of the 8 families
COLUMNS = ("claim", "expectation", "readout", "value", "interval", "verdict", "table", "figure",
           "note")
NOTE = ("exploratory; interval is the range of the family medians, not an interval over seeds, which is in "
        "the per-family table of REPORT.md")
POINTER = "r2d2_pointer.json"
CROSSCHECKS = ("crosschecks", "crosschecks_acq", "crosschecks_kernel_dim", "crosschecks_sobol_fits")

Read = Callable[[str], list[dict[str, str]]]


class Value(NamedTuple):
    """A family's number, the seeds behind it, and its interval over them where the tables give one."""

    median: float
    n_seeds: int
    low: float | None = None
    high: float | None = None


@dataclass(frozen=True)
class Condition:
    text: str
    bounds: tuple[float, ...]

    def __call__(self, value: float) -> bool:
        return bool(_TESTS[self.text](value, *self.bounds))

    def __str__(self) -> str:
        return f"{self.text} {' to '.join(str(bound) for bound in self.bounds)}"


_TESTS = {
    "below": operator.lt, "at most": operator.le, "above": operator.gt, "at least": operator.ge,
    "within": lambda value, low, high: low <= value <= high,
    "outside": lambda value, low, high: not low <= value <= high,
}


@dataclass(frozen=True)
class Readout:
    """One number per family, the condition the claim predicts and, if it has one, the opposite one."""

    what: str
    read: Callable[[Read], dict[str, Value]]
    holds: Condition
    fails: Condition | None = None
    needed: int = NEEDED
    unit: str = "families"


@dataclass(frozen=True)
class Claim:
    name: str
    expectation: str
    table: str
    figure: str
    readouts: tuple[Readout, ...] = ()
    contradicted_if: Callable = any  # of the readouts' opposite conditions
    remark: Callable[[Read], str] | None = None  # appended to the readout


# --- the numbers per family ---


def reader(folder: Path) -> Read:
    """Reads a table of `folder` as text rows, and the pointer as one row, each once.

    `FileNotFoundError` if the file is absent, which is how `merge` leaves a table without rows.
    """
    @functools.cache
    def read(name: str) -> list[dict[str, str]]:
        if name == POINTER:
            return [json.loads((Path(folder) / name).read_text())]
        with (Path(folder) / f"{name}.csv").open(newline="") as handle:
            return list(csv.DictReader(handle))
    return read


def _summary(read: Read, table: str, **where) -> dict[str, dict[str, str]]:
    """By family, the row of a summarized table that matches `where`, by default for AA at the last t.

    A row with an empty median is treated as absent.
    """
    where = {"method": AA, "t": LAST, **where}
    return {row["family"]: row for row in read(table) if row["family"] in common.FAMILIES
            and row["median"] and all(row[column] == str(value) for column, value in where.items())}


def _value(row: dict[str, str], scale: float = 1.0) -> Value:
    median, low, high = (float(row[column]) / scale for column in ("median", "low", "high"))
    return Value(median, int(row["n_seeds"]), low, high)


def summarized(table: str, **where) -> Callable[[Read], dict[str, Value]]:
    return lambda read: {family: _value(row) for family, row in _summary(read, table, **where).items()}


def _over_seeds(runs: dict[str, dict[str, float]]) -> dict[str, Value]:
    values = {}
    for family, by_seed in runs.items():
        median, low, high = common.seed_interval(np.array(list(by_seed.values())))
        values[family] = Value(median, len(by_seed), low, high)
    return values


def _combine(a: dict[str, Value], b: dict[str, Value], how: Callable) -> dict[str, Value]:
    """`how` of the two medians, on the families both have."""
    return {family: Value(how(a[family].median, b[family].median), min(a[family].n_seeds, b[family].n_seeds))
            for family in a if family in b}


def boundary_share(group: str) -> Callable[[Read], dict[str, Value]]:
    """The exact-bound share over all BO iterations: a run's bins, weighted by their iterations."""
    def read_shares(read: Read) -> dict[str, Value]:
        bins: dict[str, dict[str, list[tuple[float, int]]]] = {}
        for row in read("boundary_per_run"):
            if (row["family"] in common.FAMILIES and row["method"] == AA and row["group"] == group
                    and float(row["band"]) == 0.0):
                bins.setdefault(row["family"], {}).setdefault(row["seed"], []).append(
                    (float(row["share"]), int(row["n_iterations"])))
        return _over_seeds({
            family: {seed: sum(share * n for share, n in of_run) / sum(n for _, n in of_run)
                     for seed, of_run in by_seed.items()}
            for family, by_seed in bins.items()})
    return read_shares


def _per_run(read: Read, of_fit: Callable[[dict[str, str]], float]) -> dict[str, dict[str, float]]:
    """By family and seed, the mean of `of_fit` over the fits of AA."""
    runs: dict[str, dict[str, list[float]]] = {}
    for row in read("sampler_per_fit"):
        if row["family"] in common.FAMILIES and row["method"] == AA:
            runs.setdefault(row["family"], {}).setdefault(row["seed"], []).append(of_fit(row))
    return {family: {seed: float(np.mean(fits)) for seed, fits in by_seed.items()}
            for family, by_seed in runs.items()}


def share_excluded(read: Read) -> dict[str, Value]:
    return _over_seeds(_per_run(read, lambda row: float(row["excluded"])))


def worst_group(row: dict[str, str]) -> str | None:
    """The parameter group with the fit's largest finite R-hat; None if none is finite."""
    names = [f"r_hat_max_{group}" for group in sampler.GROUPS]
    return sampler.worst_group({name: float(row[name]) for name in names})


def share_worst_in_ell(read: Read) -> dict[str, Value]:
    """The share of a run's fits whose largest finite R-hat is a lengthscale's.

    A run without any finite R-hat does not say where the largest one sits, and is left out.
    """
    in_ell = _per_run(read, lambda row: worst_group(row) == "ell")
    finite = _per_run(read, lambda row: worst_group(row) is not None)
    kept = {family: {seed: share for seed, share in by_seed.items() if finite[family][seed] > 0}
            for family, by_seed in in_ell.items()}
    return _over_seeds({family: by_seed for family, by_seed in kept.items() if by_seed})


def worst_group_remark(read: Read) -> str:
    """The chance level of `share_worst_in_ell`, and how many of AA's fits lack a finite R-hat."""
    finite = [[math.isfinite(float(row[f"r_hat_max_{group}"])) for group in sampler.GROUPS]
              for row in read("sampler_per_fit") if row["family"] in common.FAMILIES and row["method"] == AA]
    lacking = (f"of AA's {len(finite)} fits a share of {np.mean([not any(fit) for fit in finite]):.3f} has no "
               f"finite R-hat in any group, which lowers the first share, and "
               f"{np.mean([not all(fit) for fit in finite]):.3f} lacks one in some group; " if finite else "")
    return ("100 of the 203 monitored statistics are lengthscales, so if all mixed equally badly the first "
            f"share would be about 0.49; {lacking}this locates the group that mixes worst and does not show that "
            "undetermined directions cause the failure")


def fits_ok(table: str, **where) -> Callable[[Read], str]:
    """How many of the fits behind a draw-based readout passed the convergence check."""
    def text(read: Read) -> str:
        shares = [value.median for value in
                  summarized(table, quantity="share_fits_ok", **where)(read).values()]
        return (f"share_fits_ok {np.median(shares):.2f}" if shares
                else f"no share_fits_ok at t = {where.get('t', LAST)}")
    return text


def _infogain_ratios(read: Read) -> dict[str, list[Value]]:
    """By family, the ratio at each iteration of the grid that the table holds."""
    ratios: dict[str, list[Value]] = {}
    for t in common.T_GRID:
        for family, value in summarized("infogain_by_t", quantity="ratio", t=t)(read).items():
            ratios.setdefault(family, []).append(value)
    return ratios


def largest_infogain_ratio(read: Read) -> dict[str, Value]:
    """The largest over the grid's iterations of the median over seeds, with the fewest seeds of any.

    A family that lacks an iteration is left out, as the claims are about all of them.
    """
    return {family: max(values, key=lambda value: value.median)._replace(
                n_seeds=min(value.n_seeds for value in values))
            for family, values in _infogain_ratios(read).items() if len(values) == len(common.T_GRID)}


def grid_coverage(read: Read) -> str:
    """The families that `largest_infogain_ratio` left out, and how many iterations each has."""
    needed = len(common.T_GRID)
    ratios = _infogain_ratios(read)
    short = [f"{family} {len(values)}" for family, values in ratios.items() if len(values) < needed]
    if short:
        return f"iterations found of the {needed} needed: {', '.join(short)}"
    return f"iterations found: all {needed}" if ratios else "iterations found: none"


def kernel_dim_remark(read: Read) -> str:
    """Tier C1's off-diagonal statistic of AA and PL against the dimension, which is no condition."""
    medians = {(row["cell"], row["setting"], row["D"]): float(row["median"])
               for row in _optional(read, "kernel_dim_by_D")
               if (row["quantity"], row["ell0"], row["n"]) == ("offdiag_sd_over_mean_diag", "0.5", "100")}
    if not medians:
        return "partial: D = 100 only, until Tier C1"

    def value(*key: str) -> str:
        return f"{medians[key]:#.3g}" if key in medians else "absent"
    parts = [f"{cell} {setting} {', '.join(value(cell, setting, D) for D in ('10', '100', '1000'))}"
             for cell in (AA, PL) for setting in ("sparse", "dense")]
    return ("the rule reads D = 100 only; Tier C1 (exploratory, offline, hyperparameters set and not fitted, "
            "no condition), off-diagonal sd over mean diagonal at D = 10, 100, 1000 with ell0 = 0.5 and "
            f"n = 100: {'; '.join(parts)}")


def sobol_fits_remark(read: Read) -> str:
    """Tier C2's readouts of AA's lengthscales away from the BO runs, which are no condition."""
    table = _optional(read, "lengthscale_vs_n")
    if not table:
        return ""
    head = "; Tier C2 (exploratory, fits on Sobol designs, no condition)"
    rows = [row for row in table if (row["cell"], row["n"], row["site"]) == (AA, "200", "kernel_ell")]
    ranges = [row for row in _optional(read, "profile_flatness_summary")
              if (row["cell"], row["n"], row["quantity"]) == (AA, "200", "range_likelihood")]
    if not rows:
        return f"{head}: no fit of AA at n = 200"

    def against(table: list[dict[str, str]], **where) -> str:
        medians = {row.get("group") or row.get("role"): f"{float(row['median']):#.3g}".rstrip(".") for row in table
                   if all(row[column] == value for column, value in where.items())}
        return f"{medians.get('inactive', 'absent')} against {medians.get('active', 'absent')}"
    fits = {row["family"]: f"{float(row['share_fits_ok']):.2f} of {row['n_seeds']} fits" for row in rows}
    draws = "; ".join(
        f"{family} within_contraction {against(rows, family=family, quantity='within_contraction')}, "
        f"ks {against(rows, family=family, quantity='ks')}" for family in fits)
    profiles = "; ".join(f"{family} {against(ranges, family=family)}" for family in fits)
    shares = ", ".join(f"{family} {share}" for family, share in fits.items())
    return (f"{head}, kernel_ell of AA at n = 200, inactive against active: {draws}; range of data_fit + penalty "
            f"along one such coordinate's lengthscale, inactive against active: {profiles}; share that passed "
            f"the convergence check: {shares}")


def size_difference(read: Read, method: str = AA) -> dict[str, Value]:
    return {"aligned10 minus aligned3": Value(float(row["difference"]),
                                              min(int(row["n_aligned3"]), int(row["n_aligned10"])))
            for row in read("size_contrast")
            if (row["kind"], row["method"], row["t"]) == ("size", method, str(LAST))}


def size_remark(read: Read) -> str:
    """What the difference of the two families cannot show, and the numbers to read it against."""
    random = [f"{value.median:.3f} (smallest n_seeds {value.n_seeds})"
              for value in size_difference(read, "sobol").values()]
    gaps = {row["family"]: _value(row) for row in read("size_contrast")
            if (row["kind"], row["method"], row["t"]) == ("oracle_gap", AA, str(LAST))}
    paired = ", ".join(
        f"{family} {gap.median:.3f} [{gap.low:.3f}, {gap.high:.3f}] (n_seeds {gap.n_seeds})"
        if (gap := gaps.get(family)) else f"{family} absent" for family in ("aligned3", "aligned10"))
    return ("every run has D = 100, so the dependence on d was not varied, and the first readout would be "
            "expected to hold for any method on a harder problem: the same difference for sobol "
            f"{random[0] if random else 'absent'}; "
            f"AA's log10 regret minus that of oracle_S, paired over seeds: {paired}")


def _lengthscale(read: Read, group: str, quantity: str) -> dict[str, Value]:
    return summarized("contraction_by_t", site="kernel_ell", group=group, quantity=quantity)(read)


def larger_of_contraction_and_ks(read: Read) -> dict[str, Value]:
    """Below a threshold exactly where both are."""
    return _combine(_lengthscale(read, "inactive", "contraction"), _lengthscale(read, "inactive", "ks"), max)


def contraction_gap(read: Read) -> dict[str, Value]:
    return _combine(_lengthscale(read, "active", "contraction"),
                    _lengthscale(read, "inactive", "contraction"), operator.sub)


def lengthscale_remark(read: Read) -> str:
    """What tells a chain that never moved from one that the data contracted, and the readouts on the model's
    own inactive set. Neither is a condition."""
    def number(group: str, quantity: str) -> str:
        medians = [value.median for value in _lengthscale(read, group, quantity).values()]
        return f"{np.median(medians):.3f}" if medians else "absent"
    spreads = [value.median for value in _lengthscale(read, "inactive", "within_sd").values()]
    within = (f"median {np.median(spreads):.3f}, {min(spreads):.3f} to {max(spreads):.3f} over {len(spreads)} "
              "families" if spreads else "absent")
    return (f"within_sd of the inactive kernel_ell {within}, against the prior's 1.5: a chain that stayed near "
            "its starting values pools to their distribution, uniform on (-2, 2) in the log, and not to the "
            "prior, a contraction of about 0.39 that the data did not cause; contraction and ks of kernel_ell on "
            f"model_inactive {number('model_inactive', 'contraction')} and {number('model_inactive', 'ks')}, on "
            f"the objective's inactive set {number('inactive', 'contraction')} and {number('inactive', 'ks')}")


def visited(quantity: str, total: Callable[[int], float]) -> Callable[[Read], dict[str, Value]]:
    """The visited share of the `total(2|S|)` faces or vertices."""
    return lambda read: {family: _value(row, total(int(row["n_faces"])))
                         for family, row in _summary(read, "faces_by_t", quantity=quantity).items()}


def share_moved(read: Read, table: str = "acq_by_group") -> dict[str, Value]:
    return summarized(table, group="inactive", quantity="share_moved", t="all")(read)


def gradient_ratio(read: Read, table: str = "acq_by_group", other: str = PL) -> dict[str, Value]:
    """AA over `other`, on the families where the gradient of `other` is above 0."""
    of_aa, of_other = (summarized(table, group="active", quantity="grad_start", method=method, t="all")(read)
                       for method in (AA, other))
    return _combine(of_aa, {family: value for family, value in of_other.items() if value.median > 0},
                    operator.truediv)


def replay_shares(read: Read) -> list[dict[str, str]]:
    """Per method, its replays and the shares of them that returned the stored query, and that had some
    restart end there. All families and seeds are pooled, which describes the replays."""
    by_method: dict[str, list[dict[str, str]]] = {}
    for row in _optional(read, "acq_per_replay"):
        by_method.setdefault(row["method"], []).append(row)
    return [{"method": method, "replays": str(len(rows)),
             **{flag: f"{np.mean([int(row[flag]) for row in rows]):.3f}"
                for flag in ("reproduced", "reproduced_any")}} for method, rows in by_method.items()]


def _quoted(values: dict[str, Value]) -> str:
    """A number that decides nothing, with the families and the seeds behind it."""
    if not values:
        return "none"
    return (f"{np.median([value.median for value in values.values()]):.3f} ({len(values)} families, smallest "
            f"n_seeds {min(value.n_seeds for value in values.values())})")


def replay_remark(number: Callable[..., dict[str, Value]]) -> Callable[[Read], str]:
    """`number` over the reproduced replays alone, and how many of AA's replays those are."""
    def text(read: Read) -> str:
        try:
            values = number(read, "acq_by_group_reproduced")
        except FileNotFoundError:  # as `acq_tables.py` leaves it when no replay is reproduced
            values = {}
        shares = "".join(f"of AA's {row['replays']} replays {row['reproduced']} reproduced and "
                         f"{row['reproduced_any']} with some restart at the stored query; "
                         for row in replay_shares(read) if row["method"] == AA)
        return (f"over the reproduced replays alone {_quoted(values)}; {shares}"
                f"{fits_ok('acq_by_group', group='all', t='all')(read)}")
    return text


def flat_remark(read: Read) -> str:
    """The share moved onto a bound, which is no condition, before `replay_remark`."""
    values = summarized("acq_by_group", group="inactive", quantity="share_moved_to_bound", t="all")(read)
    share = f"{np.median([value.median for value in values.values()]):.3f}" if values else "absent"
    return f"share of them moved onto a bound {share}; {replay_remark(share_moved)(read)}"


def act_remark(read: Read) -> str:
    """The ratio over the two other product kernels, which are no condition, before `replay_remark`."""
    others = ", ".join(f"over {name} {_quoted(gradient_ratio(read, other=method))}"
                       for name, method in (("PA", PA), ("dsp_map", DSP)))
    return f"the same ratio {others}; {replay_remark(gradient_ratio)(read)}"


# --- the rules ---

_RATIO = "largest over the iterations of the information gain over its ceiling"
_AT_BOUND = "coordinates at exactly 0 or 1, all BO iterations"
_EXCLUDED = Readout("share of a run's fits excluded by the convergence check", share_excluded,
                    Condition("above", (0.5,)), Condition("below", (0.05,)))

CLAIMS = (
    Claim("SC", "The sparsity prior reduces the dependence on the dimension to a dependence on the "
                "number of active coordinates (assumed, not shown).",
          "size_contrast, infogain_by_t", "regret_vs_size, infogain_ratio",
          (Readout(f"median log10 regret on aligned10 minus aligned3 at t = {LAST}", size_difference,
                   Condition("at least", (0.3,)), Condition("below", (0.3,)), 1, "contrasts"),
           Readout(_RATIO, largest_infogain_ratio,
                   Condition("below", (0.5,)), Condition("at least", (0.5,)))),
          contradicted_if=all,
          remark=lambda read: f"{size_remark(read)}; {grid_coverage(read)}; "
                              f"{fits_ok('infogain_by_t')(read)}"),
    Claim("HP-K", "The kernel matrix stays far from diagonal in any dimension.",
          "infogain_by_t", "infogain_ratio",
          (Readout(_RATIO, largest_infogain_ratio,
                   Condition("below", (0.5,)), Condition("above", (0.9,))),),
          remark=lambda read: f"{grid_coverage(read)}; {fits_ok('infogain_by_t')(read)}; "
                              f"{kernel_dim_remark(read)}"),
    Claim("HP-S", "The sampler's counterpart of a collapsed fit, a chain that does not mix, remains "
                  "possible.",
          "sampler_per_fit", "sampler_by_iteration", (_EXCLUDED,)),
    Claim("AQ-flat", "The acquisition gradient along a coordinate is proportional to its squared "
                     "amplitude, so an inactive coordinate is inherited from the starting point.",
          "acq_by_group (Tier B)", "displacement_by_group (Tier B)",
          (Readout("share of the inactive coordinates the acquisition optimizer moved, mean over the "
                   "replayed t", share_moved, Condition("below", (0.10,)), Condition("above", (0.50,))),),
          remark=flat_remark),
    Claim("AQ-act", "The acquisition surface is less flat in the active coordinates than under a "
                    "distance-based kernel.",
          "acq_by_group (Tier B)", "gradient_vs_relevance (Tier B)",
          (Readout("acquisition gradient per active coordinate at the starts, mean over the replayed t, "
                   "AA over PL",
                   gradient_ratio, Condition("at least", (2.0,)), Condition("at most", (1.0,))),),
          remark=act_remark),
    Claim("UD-ell", "The lengthscale of an inactive coordinate is determined by its prior alone.",
          "contraction_by_t", "contraction",
          (Readout(f"contraction of the inactive kernel_ell at t = {LAST}",
                   lambda read: _lengthscale(read, "inactive", "contraction"),
                   Condition("below", (0.10,)), Condition("above", (0.30,))),
           Readout("the larger of that contraction and the KS distance", larger_of_contraction_and_ks,
                   Condition("below", (0.10,))),
           Readout("active minus inactive contraction", contraction_gap,
                   Condition("at least", (0.20,)))),
          remark=lambda read: f"{lengthscale_remark(read)}; "
          + fits_ok("contraction_by_t", site="kernel_ell", group="inactive")(read) + sobol_fits_remark(read)),
    Claim("UD-prior", "The hyperprior is a modeling assumption.", POINTER,
          "none (the thesis's fig:exp-twin-over-t)"),
    Claim("UD-samp", "Directions that the data leave undetermined are demanding for the sampler.",
          "sampler_per_fit", "sampler_by_iteration",
          (Readout("share of a run's fits whose largest finite R-hat is a lengthscale's", share_worst_in_ell,
                   Condition("at least", (0.5,)), Condition("at most", (0.2,))),
           replace(_EXCLUDED, fails=None)),
          remark=worst_group_remark),
    Claim("BD-act", "The active coordinates have a preference for the boundary, present already in the "
                    "prior.",
          "boundary_per_run", "boundary_by_iteration",
          (Readout(f"share of the active, interior-optimum {_AT_BOUND}",
                   boundary_share("active_opt_interior"),
                   Condition("above", (0.10,)), Condition("below", (0.02,))),),
          remark=lambda read: 'only the preference itself is read: "present already in the prior" is not '
                              "measured by the boundary share"),
    Claim("BD-inact", "The inactive coordinates are not moved.",
          "boundary_per_run", "boundary_by_iteration, inheritance",
          (Readout(f"share of the inactive {_AT_BOUND}", boundary_share("inactive"),
                   Condition("below", (0.02,)), Condition("above", (0.10,))),)),
    Claim("BD-faces", "The uncertainty at the boundary is resolved on the 2|S| faces, not at the 2^|S| "
                      "vertices.",
          "faces_by_t", "none",
          (Readout(f"share of the 2|S| faces visited by t = {LAST}",
                   visited("faces_visited", lambda n_faces: n_faces),
                   Condition("at least", (0.9,)), Condition("below", (0.5,))),
           Readout("share of the 2^|S| vertices visited",
                   visited("vertices_visited", lambda n_faces: 2.0 ** (n_faces // 2)),
                   Condition("at most", (0.5,)), Condition("above", (0.5,)))),
          remark=lambda read: "with |S| = 10 (aligned10) the vertex condition cannot fail (180 queries, 1024 "
                              "vertices), and elsewhere it fails only from more than 16 distinct vertices for "
                              "|S| = 5 (interaction_g*), 32 for |S| = 6 (anti_aligned) and 128 for |S| = 8 "
                              "(decoupled) among the 180 queries, so in every family but aligned3 the verdict "
                              "rests mostly on the faces"),
    Claim("EXPL", "The search is local in the active coordinates and like random search in the inactive "
                  "ones.",
          "otsd_by_t", "otsd_ratio",
          (Readout(f"tour length over that of random search at t = {LAST}, active space",
                   summarized("otsd_by_t", space="active", quantity="ratio_to_sobol"),
                   Condition("below", (0.8,)), Condition("at least", (1.0,))),
           Readout("the same, inactive space",
                   summarized("otsd_by_t", space="inactive", quantity="ratio_to_sobol"),
                   Condition("within", (0.8, 1.2)), Condition("outside", (0.8, 1.2))))),
)


def judge(claim: Claim, read: Read) -> tuple[dict[str, str], list[tuple[Readout, dict[str, Value]]]]:
    """The claim's row of `verdicts.csv`, and the numbers per family it rests on."""
    row = {**dict.fromkeys(COLUMNS, ""), "claim": claim.name, "expectation": claim.expectation,
           "table": claim.table, "figure": claim.figure, "verdict": "not determined",
           "note": NOTE}
    try:
        if claim.table == POINTER:
            return {**row, "value": read(POINTER)[0]["snapshot"],
                    "readout": "tested by the existing comparison of the two priors, not judged here"}, []
        found = [(readout, readout.read(read)) for readout in claim.readouts]
        remark = [claim.remark(read)] if claim.remark else []
    except FileNotFoundError:
        return {**row, "readout": "table missing"}, []

    texts, held, failed = [], [], []
    for readout, values in found:
        medians = [value.median for value in values.values()]
        n_held = sum(map(readout.holds, medians))
        counts = f"{readout.holds} on {n_held}"
        held.append(n_held >= readout.needed)
        if readout.fails:
            n_failed = sum(map(readout.fails, medians))
            counts += f", {readout.fails} on {n_failed}"
            failed.append(n_failed >= readout.needed)
        texts.append(f"{readout.what}: {counts} of {len(values)} {readout.unit}")
    n_seeds = [value.n_seeds for _, values in found for value in values.values()]
    seeds = f"smallest n_seeds {min(n_seeds)}" if n_seeds else "no family found, so no n_seeds"
    row["readout"] = "; ".join([*texts, *remark, seeds])
    numbers = [[value.median for value in values.values()] for _, values in found]
    row["value"] = "; ".join(f"{np.median(m):.3f}" if m else "none" for m in numbers)
    row["interval"] = "; ".join(f"{min(m):.3f} to {max(m):.3f}" if len(m) > 1 else "none" for m in numbers)
    if all(held):
        row["verdict"] = "supported"
    elif claim.contradicted_if(failed):
        row["verdict"] = "contradicted"
    return row, found


# --- the report ---

INTRO = """\
These analyses are exploratory and outside the preregistered questions SQ1 to SQ3.

# Mechanism analyses: report on the output `{stamp}`

They ask whether the mechanisms that Section 4.9 of the thesis describes show up in the stored runs. No
verdict below alters a preregistered conclusion, and no p-value is confirmatory.

- **Seeds are the unit.** A run gives one number per cell of a table. Intervals are 95 % bootstrap
  intervals of the median over seeds, 10 per objective family and 5 per Bencher task, and are wide.
  Iterations of a run and draws of a fit are not independent replicates.
- **Draws are draws.** The hyperparameter readouts describe the draws the BO loop used, many of whose
  fits failed the convergence check. They are not a posterior, and are to be read beside
  `share_fits_ok`.
"""
VERDICTS = """
## Verdicts

The rules stand in the docstring of `report.py`. They were fixed before these tables were made, with one
exception. AQ-act's comparator was changed from PA to PL on 2026-12-22, after a whole-branch review found
that PA's kernel is not distance-based, which the claim's sentence requires. At that time replay records
existed for one objective and seed only (aligned3, seed 0): from smoke jobs, AA, PL, `dsp_map` and
`oracle_S` at two iterations, and from a GPU probe, AA at one to four iterations and PL at four by the time
the code was changed. The smoke records had been looked at before the change, the gradients at the stored
query of AA, PL and `dsp_map` included. The gradients at the starting points, which the rule reads, had not
been tabulated for more than that one objective, and the ratio of AA to PA could not be formed at all, PA
not having been replayed. No table of the replays over more than one objective existed. That review moved
no threshold. Until it, UD-prior was called supported because the earlier comparison exists; it reads no
number and is now not judged here.

The rules read the cell AA (`additive-amplitude`) on the synthetic families, and need at least 6 of the 8.
`value` is the median of the families' medians over seeds and `interval` the range of those medians, one
entry per part of the readout, or "none" for a single number; the intervals over seeds are in the table per
family below. The rules do not ask for a number of seeds, so each readout ends with the smallest one it
used. That every fit of AA is excluded (HP-S, and one of the two conditions of UD-samp), and that inactive
coordinates sit at the bounds in some runs (BD-inact), was known when the rules were written.
"""
PER_FAMILY = """
### The numbers per family

The median over seeds and, where a table gives one, its interval over seeds.
"""


@dataclass(frozen=True)
class Section:
    title: str
    tables: tuple[str, ...]
    figures: tuple[str, ...]
    caveat: str


_CIRCULAR = ("On the Bencher tasks the dominant/secondary split is defined from where the best points sit "
             "on the border. A boundary share split that way is circular and is to be read only beside "
             "the unsplit share.")
SECTIONS = (
    Section("Boundary, inheritance and faces (A1)",
            ("boundary_by_t", "boundary_per_run", "inheritance_by_bin", "faces_by_t", "dominant"),
            ("boundary_by_iteration", "boundary_bencher", "inheritance"),
            "A preference for the boundary is read only on `active_opt_interior`: where the optimum "
            f"itself is at a bound, a query there may be right. {_CIRCULAR}"),
    Section("Exploration (A2)", ("otsd_by_t",), ("otsd_ratio", "otsd_bencher"),
            "The tour covers all evaluated points, the shared initial design included, so the ratio to "
            "random search starts at 1."),
    Section("Sampler (A3)", ("sampler_by_bin", "sampler_per_fit", "sampler_all_fits"),
            ("sampler_by_iteration",),
            "Only the mean number of steps per fit was stored, so the share of saturated transitions is "
            "bounded and not known. The verdict of UD-samp rests on which parameter group has the largest "
            "R-hat. That locates the group that mixes worst, and does not show that undetermined "
            "directions cause the failure. "
            "`sampler_all_fits` pools the fits and is a description, not an inference over seeds."),
    Section("Hyperparameters (A4)", ("trajectory_by_t", "contraction_by_t", "contraction_by_t_okfits"),
            ("hyper_trajectories", "hyper_trajectories_bencher", "contraction"),
            "The draws are read as they are, with `share_fits_ok`. On `model_active` and "
            "`model_inactive` only `kernel_ell` is compared with its prior: these groups threshold the "
            "cell's own local scales, so a contraction of those scales would measure the selection. The "
            "lengthscale cells therefore have no contraction there."),
    Section("The R2-D2 prior (A5)", (), (),
            "The comparison of the half-Cauchy with the R2-D2 prior is neither repeated nor judged here. Where it "
            "was found, `tables/r2d2_pointer.json` names its files; without that file, UD-prior reads \"table "
            "missing\"."),
    Section("Regret and problem size (A6)", ("regret", "size_contrast"), ("regret_vs_size",),
            "Equal seeds of aligned3 and aligned10 are different functions, so that contrast is unpaired, "
            "and the families differ in more than the number of active coordinates. The p-values are not "
            "corrected."),
    Section("Information gain (A6)", ("infogain_by_t", "infogain_per_fit", "infogain_by_t_okfits"),
            ("infogain_ratio",),
            "A ratio of 1 is a diagonal kernel matrix. The queries crowd together as a run proceeds, "
            "which alone lowers the ratio, and the runs have D = 100 only. The draws are those the loop "
            "used; read them with `share_fits_ok`."),
    Section("Acquisition optimizer (B)", ("acq_by_group", "acq_by_group_reproduced", "acq_per_replay"),
            ("displacement_by_group", "pool_provenance", "lbfgs_iterations", "gradient_vs_relevance"),
            "Exploratory, and on the synthetic families only. A replay runs the acquisition optimizer again "
            "on the draws the loop used, not a posterior. Its pool, starts and ends are one draw of the "
            "optimizer's randomness, so statements about them are about the optimizer, and about the stored "
            "query only where the replay returned it (`reproduced`). The gradients at the stored query need "
            "no replay: they follow from the data and the draws."),
    Section("Kernel and dimension (C1)", ("kernel_dim_by_D", "kernel_dim"),
            ("kernel_dim_heatmap", "offdiag_vs_D"),
            "Exploratory, computed offline and not from the stored runs. The hyperparameters are set (`dense`, "
            "`sparse`) or prior draws (`prior`), never fitted, so nothing here says which setting the runs "
            "were in. The unit is the repetition, an objective and its design. The heatmap shows "
            "the gradient of the likelihood alone (`grad_lik_*`). That of the whole potential "
            "(`grad_abs_mean__*`) includes the prior, whose part for `kernel_ell` is log(ell0) / 1.5^2 at any "
            "D, so where it does not vanish the data need not inform the lengthscale. "
            "In `dense` and `sparse`, `product-amplitude` has a constant term that is not small against its "
            "diagonal, so its matrix is not diagonal there for a reason other than the one HP-K names. Where D "
            "exceeds n, the coordinates of a Sobol design are correlated, which keeps the additive kernels in "
            "`dense` further from diagonal than independent points would."),
    Section("Lengthscales on Sobol designs (C2)",
            ("lengthscale_vs_n", "profile_flatness_summary", "profile_flatness", "profile"),
            ("lengthscale_vs_n", "profile_active_inactive"),
            "Exploratory: new fits of the four cells with the loop's sampler settings, on Sobol designs instead of "
            "the points a run chose. The readouts describe the draws each fit kept, and are to be read beside "
            "`share_fits_ok`. A fit keeps 16 autocorrelated draws, so `within_contraction` is biased upward: read "
            "the contrast between the active and the inactive group. The profiles are conditional, one parameter "
            "moved with all others fixed at one kept draw, so a flat profile says that the data do not inform "
            "that parameter there, not everywhere. In the lengthscale cells the profiled parameter is also the "
            "coordinate's relevance."),
)


def markdown_table(rows: list[dict]) -> str:
    def line(cells) -> str:
        return "| " + " | ".join(str(cell).replace("|", r"\|").replace("\n", " ") for cell in cells) + " |"
    return "\n".join([line(rows[0]), line("---" for _ in rows[0]), *(line(row.values()) for row in rows)])


def _optional(read: Read, name: str) -> list[dict[str, str]]:
    try:
        return read(name)
    except FileNotFoundError:
        return []


def inventory_counts(rows: list[dict[str, str]]) -> dict[str, dict[str, int]]:
    return {scope: {column: sum(int(row[column]) for row in rows if row["family"] in names)
                    for column in ("expected", "found", "complete")}
            for scope, names in (("synthetic", common.FAMILIES), ("bencher", common.BENCH_TASKS))}


def crosschecks(read: Read) -> list[dict[str, str]]:
    """Those of the Tier A tables, the replay tables, and the Tier C1 and C2 tables."""
    return [row for name in CROSSCHECKS for row in _optional(read, name)]


def crosscheck_counts(rows: list[dict[str, str]]) -> dict[str, int]:
    found = Counter(row["passed"] for row in rows)
    return {"passed": found["1"], "failed": found["0"], "not_applicable": found[""]}


def per_family(found: list[tuple[Readout, dict[str, Value]]]) -> list[dict[str, str]]:
    """One row per readout and one column per family; a readout two claims share appears once."""
    def cell(value: Value | None) -> str:
        if value is None:
            return ""
        interval = "" if value.low is None else f" [{value.low:.3f}, {value.high:.3f}]"
        return f"{value.median:.3f}{interval}"
    return list({readout.what: {"readout": readout.what,
                                **{family: cell(values.get(family)) for family in common.FAMILIES}}
                 for readout, values in found if readout.unit == "families"}.values())


def crosscheck_text(rows: list[dict[str, str]]) -> str:
    if not rows:
        return "The table `crosschecks` is absent."
    counts = crosscheck_counts(rows)
    order = {"0": 0, "1": 1, "": 2}
    results = {"0": "FAILED", "1": "passed", "": "not applicable"}
    table = [{"result": results[row["passed"]], **{k: v for k, v in row.items() if k != "passed"}}
             for row in sorted(rows, key=lambda row: order[row["passed"]])]
    return (f"{counts['failed']} failed, {counts['passed']} passed, {counts['not_applicable']} not "
            "applicable: a check that needs more runs than this output covers, or that is not one of "
            f"pass or fail. Failures come first.\n\n{markdown_table(table)}")


def inventory_text(rows: list[dict[str, str]], shown: int = 20) -> str:
    """The counts, and the first `shown` runs with a reason."""
    if not rows:
        return "The table `inventory` is absent."
    counts = [{"runs": scope, **found} for scope, found in inventory_counts(rows).items()]
    text = markdown_table(counts)
    reasons = [{"run": f"{row['family']}/{row['method']}/seed{int(row['seed']):02d}",
                "complete": row["complete"], "reason": row["reason"]} for row in rows if row["reason"]]
    if reasons:
        text += (f"\n\n{len(reasons)} runs were left out of all tables, or, if complete, of the "
                 f"contraction only. The first {min(shown, len(reasons))}; `tables/inventory.csv` has "
                 f"all:\n\n{markdown_table(reasons[:shown])}")
    return text


def section_text(section: Section, notes: dict[str, str]) -> str:
    """A table without a note is one that was not written."""
    lines = [f"- `tables/{name}.csv`: {notes.get(name, 'absent in this output.')}"
             for name in section.tables]
    if section.figures:
        lines.append("- Figures, each drawn if its table is there: "
                     + ", ".join(f"`figures/{name}`" for name in section.figures) + ".")
    return "\n\n".join([f"## {section.title}", section.caveat, *(["\n".join(lines)] if lines else [])])


def report_text(stamp: str, verdicts: list[dict], found: list, read: Read) -> str:
    notes = {row["table"]: row["note"]
             for name in ("notes", "notes_acq", "notes_kernel_dim", "notes_sobol_fits") for row in _optional(read, name)}
    named = {name for section in SECTIONS for name in section.tables}
    named |= {"inventory", *CROSSCHECKS}
    others = [f"- `tables/{name}.csv`: {note}" for name, note in notes.items() if name not in named]
    return "\n".join([
        INTRO.format(stamp=stamp), VERDICTS.strip(), "",
        markdown_table([{k: v for k, v in row.items() if k != "note"} for row in verdicts]), PER_FAMILY,
        markdown_table(per_family(found)) if found else "No table that a rule reads is present.",
        "\n## Cross-checks\n", crosscheck_text(crosschecks(read)),
        "\n## Inventory\n", inventory_text(_optional(read, "inventory")), "",
        "\n\n".join(section_text(section, notes) for section in SECTIONS),
        *(["\nThe share of each method's replays that returned the stored query (`reproduced`), and that had "
           "some restart end there (`reproduced_any`), over all families and seeds (exploratory):\n",
           markdown_table(shares)] if (shares := replay_shares(read)) else []),
        *(["\n## Other tables\n", *others] if others else []),
    ]) + "\n"


def git_head(repo: Path) -> str:
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()


def write_report(out: Path, repo: Path) -> None:
    out = Path(out).resolve()
    if not (out / "tables").is_dir():
        raise FileNotFoundError(f"no {out}/tables: run `tier_a.py merge` first")
    read = reader(out / "tables")
    judged = [judge(claim, read) for claim in CLAIMS]
    verdicts = [row for row, _ in judged]
    common.write_csv(out / "verdicts.csv", verdicts)
    (out / "REPORT.md").write_text(
        report_text(out.name, verdicts, [pair for _, pairs in judged for pair in pairs], read))
    (out / "summary.json").write_text(json.dumps({
        "stamp": out.name, "report_git_head": git_head(repo),
        "python": sys.version.split()[0], "numpy": np.__version__,
        "inventory": inventory_counts(_optional(read, "inventory")),
        "crosschecks": crosscheck_counts(crosschecks(read)),
    }, indent=2) + "\n")
    for row in verdicts:
        print(f"{row['claim']}: {row['verdict']}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verdicts and report of the exploratory analyses.")
    parser.add_argument("--out", type=Path, required=True, help="the output directory with tables/")
    parser.add_argument("--repo", type=Path, required=True, help="the repository root")
    args = parser.parse_args(argv)
    write_report(args.out, args.repo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
