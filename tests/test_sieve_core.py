"""Unit tests for weave.sieve.core — fully deterministic, no scipy calls."""

import numpy as np
import pandas as pd
import pytest

from weave.sieve.core import (
    OrderConstraint,
    ProximityConstraint,
    Sieve,
    build_cost_function,
    default_proximity_penalty,
    optimize_order,
)


# ---------------------------------------------------------------------------
# Sieve.position_bounds
# ---------------------------------------------------------------------------

class TestSievePositionBounds:
    def test_single_band(self):
        sieve = Sieve(
            bands=pd.Series({"a": "x", "b": "x", "c": "x"}),
            band_order=["x"],
        )
        bounds = sieve.position_bounds()
        assert bounds == {"a": (0, 2), "b": (0, 2), "c": (0, 2)}

    def test_two_bands(self, two_band_sieve):
        bounds = two_band_sieve.position_bounds()
        assert bounds["a"] == (0, 1)
        assert bounds["b"] == (0, 1)
        assert bounds["c"] == (2, 3)
        assert bounds["d"] == (2, 3)

    def test_contiguous_across_three_bands(self, sample_sieve):
        bounds = sample_sieve.position_bounds()
        assert bounds["alpha"] == (0, 1)
        assert bounds["beta"]  == (0, 1)
        assert bounds["gamma"] == (2, 3)
        assert bounds["delta"] == (2, 3)
        assert bounds["eps"]   == (4, 5)
        assert bounds["zeta"]  == (4, 5)

    def test_empty_band_is_skipped(self):
        sieve = Sieve(
            bands=pd.Series({"a": "lo", "b": "hi"}),
            band_order=["lo", "mid", "hi"],   # "mid" has no items
        )
        bounds = sieve.position_bounds()
        assert bounds["a"] == (0, 0)
        assert bounds["b"] == (1, 1)

    def test_single_item_per_band(self):
        sieve = Sieve(
            bands=pd.Series({"x": "p", "y": "q", "z": "r"}),
            band_order=["p", "q", "r"],
        )
        bounds = sieve.position_bounds()
        assert bounds == {"x": (0, 0), "y": (1, 1), "z": (2, 2)}


# ---------------------------------------------------------------------------
# Sieve.bands_crossed
# ---------------------------------------------------------------------------

class TestSieveBandsCrossed:
    def test_same_band_zero(self, sample_sieve):
        assert sample_sieve.bands_crossed(["alpha", "beta"]) == 0

    def test_adjacent_bands_one(self, sample_sieve):
        assert sample_sieve.bands_crossed(["beta", "gamma"]) == 1

    def test_spanning_all_bands(self, sample_sieve):
        assert sample_sieve.bands_crossed(["alpha", "gamma", "zeta"]) == 2

    def test_single_item_zero(self, sample_sieve):
        assert sample_sieve.bands_crossed(["alpha"]) == 0

    def test_empty_group_zero(self, sample_sieve):
        assert sample_sieve.bands_crossed([]) == 0

    def test_unknown_items_ignored(self, sample_sieve):
        # "GHOST" is not in the sieve — should not affect the count
        assert sample_sieve.bands_crossed(["alpha", "GHOST"]) == 0
        assert sample_sieve.bands_crossed(["alpha", "GHOST", "zeta"]) == 2


# ---------------------------------------------------------------------------
# default_proximity_penalty
# ---------------------------------------------------------------------------

class TestDefaultProximityPenalty:
    def test_zero(self):
        assert default_proximity_penalty(0) == pytest.approx(5.0)

    def test_one(self):
        assert default_proximity_penalty(1) == pytest.approx(25.0)

    def test_two(self):
        assert default_proximity_penalty(2) == pytest.approx(45.0)


# ---------------------------------------------------------------------------
# build_cost_function — proximity
# ---------------------------------------------------------------------------

class TestBuildCostProximity:
    def test_zero_spread_costs_nothing(self, two_band_sieve):
        cost = build_cost_function(
            ["a", "b"], two_band_sieve,
            [ProximityConstraint(groups=[["a", "b"]])],
        )
        # both items at position 0.5 → spread = 0
        assert cost(np.array([0.5, 0.5])) == pytest.approx(0.0)

    def test_spread_within_one_band(self, two_band_sieve):
        cost = build_cost_function(
            ["a", "b"], two_band_sieve,
            [ProximityConstraint(groups=[["a", "b"]], penalty=lambda n: 5.0)],
        )
        # a at 0, b at 1 → spread = 1, penalty = 5
        assert cost(np.array([0.0, 1.0])) == pytest.approx(5.0)

    def test_cross_band_penalty_applied(self, two_band_sieve):
        cost = build_cost_function(
            ["a", "b", "c", "d"], two_band_sieve,
            [ProximityConstraint(groups=[["a", "c"]])],   # crosses 1 boundary
        )
        # default penalty(1) = 25; spread = |pos_a - pos_c|
        # positions: a=0, b=1, c=2, d=3 → spread = 2 → cost = 50
        assert cost(np.array([0.0, 1.0, 2.0, 3.0])) == pytest.approx(50.0)

    def test_multiple_groups_additive(self, two_band_sieve):
        cost = build_cost_function(
            ["a", "b", "c", "d"], two_band_sieve,
            [ProximityConstraint(
                groups=[["a", "b"], ["c", "d"]],
                penalty=lambda n: 1.0,
            )],
        )
        # a=0, b=1: spread 1; c=2, d=3: spread 1 → total = 2
        assert cost(np.array([0.0, 1.0, 2.0, 3.0])) == pytest.approx(2.0)

    def test_group_smaller_than_two_skipped(self, two_band_sieve):
        cost = build_cost_function(
            ["a", "b"], two_band_sieve,
            [ProximityConstraint(groups=[["a", "UNKNOWN"]])],
        )
        # "UNKNOWN" not in items → group shrinks to 1 item → ignored
        assert cost(np.array([0.0, 1.0])) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# build_cost_function — order
# ---------------------------------------------------------------------------

class TestBuildCostOrder:
    def test_no_violation(self, two_band_sieve):
        scores = pd.Series({"a": 2, "b": 1})
        cost = build_cost_function(
            ["a", "b"], two_band_sieve,
            [OrderConstraint(scores=scores, penalty=3.0)],
        )
        # a(score 2) at pos 0, b(score 1) at pos 1 → a first → correct
        assert cost(np.array([0.0, 1.0])) == pytest.approx(0.0)

    def test_violation(self, two_band_sieve):
        scores = pd.Series({"a": 2, "b": 1})
        cost = build_cost_function(
            ["a", "b"], two_band_sieve,
            [OrderConstraint(scores=scores, penalty=3.0)],
        )
        # a(score 2) at pos 1, b(score 1) at pos 0 → a after b → violation
        assert cost(np.array([1.0, 0.0])) == pytest.approx(3.0)

    def test_equal_scores_no_penalty(self, two_band_sieve):
        scores = pd.Series({"a": 1, "b": 1})
        cost = build_cost_function(
            ["a", "b"], two_band_sieve,
            [OrderConstraint(scores=scores)],
        )
        assert cost(np.array([1.0, 0.0])) == pytest.approx(0.0)

    def test_constraint_only_within_band(self, two_band_sieve):
        # a (lo) and c (hi) have scores, but they're in different bands —
        # order constraint must NOT penalise cross-band pairs
        scores = pd.Series({"a": 10, "b": 1, "c": 5, "d": 0})
        cost = build_cost_function(
            ["a", "b", "c", "d"], two_band_sieve,
            [OrderConstraint(scores=scores)],
        )
        # a before b (lo band): score 10 > 1, pos 0 < 1 → ok
        # c before d (hi band): score 5 > 0, pos 2 < 3 → ok
        assert cost(np.array([0.0, 1.0, 2.0, 3.0])) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# optimize_order — structural guarantees (seed for reproducibility)
# ---------------------------------------------------------------------------

class TestOptimizeOrder:
    DE_OPTS = dict(seed=42, workers=1)

    def test_returns_all_items(self, sample_sieve):
        items = ["alpha", "beta", "gamma", "delta", "eps", "zeta"]
        result = optimize_order(items, sample_sieve, [], **self.DE_OPTS)
        assert sorted(result) == sorted(items)

    def test_respects_band_partition(self, sample_sieve):
        items = ["alpha", "beta", "gamma", "delta", "eps", "zeta"]
        result = optimize_order(items, sample_sieve, [], **self.DE_OPTS)
        lo_pos  = [result.index(x) for x in ["alpha", "beta"]]
        mid_pos = [result.index(x) for x in ["gamma", "delta"]]
        hi_pos  = [result.index(x) for x in ["eps",   "zeta"]]
        assert max(lo_pos)  < min(mid_pos)
        assert max(mid_pos) < min(hi_pos)

    def test_proximity_pulls_items_to_band_edge(self, two_band_sieve):
        # group [a, c]: a in lo (0-1), c in hi (2-3)
        # optimal: a at pos 1 (rightmost of lo), c at pos 2 (leftmost of hi)
        items = ["a", "b", "c", "d"]
        constraints = [ProximityConstraint(groups=[["a", "c"]])]
        result = optimize_order(items, two_band_sieve, constraints, **self.DE_OPTS)
        assert result.index("a") > result.index("b")   # a last in lo band
        assert result.index("c") < result.index("d")   # c first in hi band
