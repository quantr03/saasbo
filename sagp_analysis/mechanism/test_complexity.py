"""Tests of `complexity.py`: contrasts worked out by hand, and the row format on the fixture's tree."""
from __future__ import annotations

import dataclasses
import math
import sys
from pathlib import Path

import pytest
from scipy import stats

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(HERE)]

import common  # noqa: E402
import fixture  # noqa: E402
from complexity import regret_rows, size_contrast  # noqa: E402

AA, DSP, SOBOL = fixture.METHODS


def z_rows(family, method, zs, t=199):
    """Rows in the format of `regret_rows`, for seeds 0, 1, ... of one family and method."""
    return [{"family": family, "method": method, "seed": s, "t": t, "z": z} for s, z in enumerate(zs)]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = fixture.build(tmp_path_factory.mktemp("complexity") / "runs")
    return common.load_run(root / "aligned3" / AA / "seed00")


def with_regret(run, regrets):
    """`run` with its rows replaced by one per item of `regrets`, a dict from t to the regret."""
    template = run.rows[0]
    return dataclasses.replace(
        run, rows=[{**template, "t": str(t), "regret": repr(r)} for t, r in regrets.items()])


def test_regret_rows(run):
    rows = regret_rows(with_regret(run, {20: 0.1, 21: 0.05, 30: 1e-3, 199: 0.0}))
    assert [(r["family"], r["method"], r["seed"], r["t"]) for r in rows] == [
        ("aligned3", AA, 0, t) for t in (20, 30, 199)]
    assert [r["z"] for r in rows] == pytest.approx([-1.0, -3.0, -8.0])


def test_regret_rows_on_another_grid(run):
    assert [(r["t"], r["z"]) for r in regret_rows(run, ts=(4, 7, 8))] == [
        (4, pytest.approx(math.log10(0.6))), (7, pytest.approx(math.log10(0.2)))]


def test_regret_rows_without_a_known_optimum(run):
    assert regret_rows(with_regret(run, {20: float("nan"), 30: float("nan")})) == []


def test_size_contrast_on_fixture():
    # Every value of aligned3 is below every one of aligned10: U = 0, and of the C(6, 3) = 20 equally
    # likely splits, the two extreme ones are as far out, so p = 0.1.
    rows = (z_rows("aligned3", AA, [-1.6, -1.5, -1.4]) + z_rows("aligned10", AA, [-0.9, -1.0, -1.1])
            + z_rows("aligned3", "oracle_S", [-1.5, -1.0, -1.4]))
    size, gap = size_contrast(rows)
    assert size == {
        "kind": "size", "method": AA, "t": 199,
        "median_aligned3": -1.5, "median_aligned10": -1.0, "difference": pytest.approx(0.5),
        "n_aligned3": 3, "n_aligned10": 3, "p": pytest.approx(0.1),
    }
    # Gaps -0.1, -0.5 and 0.0: two negative, one tie, which leaves n = 2 and p = 2 / 2^2.
    assert gap == {
        "kind": "oracle_gap", "family": "aligned3", "method": AA, "t": 199,
        "median": pytest.approx(-0.1), "low": pytest.approx(-0.5), "high": pytest.approx(0.0),
        "n_seeds": 3, "n_negative": 2, "n_ties": 1, "p": pytest.approx(0.5),
    }


def test_size_contrast_is_exact_without_ties():
    # Ten seeds a side, completely separated: two of the C(20, 10) splits are as extreme.
    small, large = [-3.0 - 0.1 * s for s in range(10)], [-1.0 - 0.1 * s for s in range(10)]
    (size,) = size_contrast(z_rows("aligned3", AA, small) + z_rows("aligned10", AA, large))
    assert size["p"] == pytest.approx(2 / math.comb(20, 10), rel=1e-9)


def test_size_contrast_with_ties_uses_the_approximation():
    # Two values at the floor of the regret tie; the exact distribution assumes that none do.
    small, large = [-8.0, -8.0, -7.0, -6.0], [-5.0, -4.0, -3.0, -2.0]
    (size,) = size_contrast(z_rows("aligned3", AA, small) + z_rows("aligned10", AA, large))
    expected = stats.mannwhitneyu(large, small, method="asymptotic").pvalue
    assert size["p"] == pytest.approx(expected)


def test_oracle_gap_pairs_by_seed():
    rows = z_rows("decoupled", "oracle_S", [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    rows += [r for r in reversed(z_rows("decoupled", AA, [9.0, 0.5, 1.5, 2.5, 3.5, 4.5])) if r["seed"]]
    (gap,) = size_contrast(rows)
    assert (gap["n_seeds"], gap["n_negative"], gap["n_ties"]) == (5, 5, 0)
    assert gap["median"] == gap["low"] == gap["high"] == -0.5
    assert gap["p"] == pytest.approx(2 / 2**5)


def test_oracle_gap_of_ties_only():
    (gap,) = size_contrast(z_rows("aligned3", "oracle_S", [-8.0, -8.0])
                           + z_rows("aligned3", AA, [-8.0, -8.0]))
    assert (gap["n_negative"], gap["n_ties"], gap["p"]) == (0, 2, 1.0)


def test_contrasts_are_separate_by_t():
    rows = [r for t, shift in ((100, 1.0), (199, 2.0)) for r in
            z_rows("aligned3", AA, [0.0, 0.1], t) + z_rows("aligned10", AA, [shift, shift + 0.1], t)]
    assert [(r["t"], r["difference"]) for r in size_contrast(rows)] == [
        (100, pytest.approx(1.0)), (199, pytest.approx(2.0))]


def test_absent_families_and_methods_have_no_rows():
    assert size_contrast([]) == []
    assert size_contrast(z_rows("aligned3", AA, [0.0]) + z_rows("aligned10", DSP, [0.0])) == []
    assert size_contrast(z_rows("aligned3", "oracle_S", [0.0])) == []


def test_oracle_itself_has_a_size_row():
    (row,) = size_contrast(z_rows("aligned3", "oracle_S", [0.0, 0.1])
                           + z_rows("aligned10", "oracle_S", [1.0, 1.1]))
    assert row["kind"] == "size" and math.isclose(row["difference"], 1.0)
