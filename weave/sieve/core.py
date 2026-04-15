"""
Core data structures and optimisation logic for weave.sieve.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, List

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution


# ---------------------------------------------------------------------------
# Default penalty (module-level so it is picklable for joblib caching)
# ---------------------------------------------------------------------------

def default_proximity_penalty(n_bands_crossed: int) -> float:
    """Default penalty multiplier for a proximity group.

    Returns ``5 + 20 * n_bands_crossed``, so a group that spans two bands is
    four times more expensive per unit of spread than one confined to a single
    band.
    """
    return 5.0 + 20.0 * n_bands_crossed


# ---------------------------------------------------------------------------
# Sieve
# ---------------------------------------------------------------------------

@dataclass
class Sieve:
    """An ordered partition of items into named bands.

    A sieve assigns each item to a band and defines the order in which bands
    appear in the final sequence.  All items in band *B_i* precede all items
    in band *B_{i+1}*; within a band items can move freely.

    Parameters
    ----------
    bands:
        A :class:`pandas.Series` whose index contains the item labels and
        whose values are the band label each item belongs to.
    band_order:
        Ordered sequence of band labels.  Items in ``band_order[0]`` will
        occupy the lowest positions; items in ``band_order[-1]`` the highest.
        Bands absent from *bands* are silently skipped.
    """

    bands: pd.Series
    band_order: List[Any]

    def position_bounds(self) -> dict[Any, tuple[int, int]]:
        """Compute ``(lo, hi)`` integer position bounds for every item.

        Items in the same band share the same ``(lo, hi)`` interval; the
        optimiser can place them anywhere within that range.

        Returns
        -------
        dict
            Mapping ``item_label -> (lo, hi)``.
        """
        bounds: dict[Any, tuple[int, int]] = {}
        lo = 0
        for band in self.band_order:
            items_in_band = self.bands[self.bands == band].index.tolist()
            if not items_in_band:
                continue
            hi = lo + len(items_in_band) - 1
            for item in items_in_band:
                bounds[item] = (lo, hi)
            lo = hi + 1
        return bounds

    def bands_crossed(self, group: list) -> int:
        """Number of band boundaries crossed by a set of items.

        A group confined to one band crosses 0 boundaries; a group spanning
        *k* distinct bands crosses *k* - 1 boundaries.  Items not present in
        the sieve are silently ignored.
        """
        known = [item for item in group if item in self.bands.index]
        if not known:
            return 0
        band_indices = [
            self.band_order.index(self.bands[item]) for item in known
        ]
        return max(band_indices) - min(band_indices)


# ---------------------------------------------------------------------------
# Constraints
# ---------------------------------------------------------------------------

@dataclass
class ProximityConstraint:
    """Items in each group should be positioned close together.

    For every group the cost contribution is::

        penalty(bands_crossed) × (max_position − min_position)

    Parameters
    ----------
    groups:
        List of groups; each group is a list of item labels that should
        cluster together in the final ordering.
    penalty:
        Callable ``(n_bands_crossed: int) -> float`` giving the cost
        multiplier per unit of positional spread.  Defaults to
        :func:`default_proximity_penalty` (``5 + 20n``).

        .. note::
            When passing a ``cache`` to :func:`optimize_order` the penalty
            must be a picklable callable (a named function, not a ``lambda``).
            The default is always picklable.
    """

    groups: List[List[Any]]
    penalty: Callable[[int], float] = field(
        default_factory=lambda: default_proximity_penalty
    )


@dataclass
class OrderConstraint:
    """Within each band, higher-scored items should precede lower-scored ones.

    Cost is a fixed *penalty* for every pair ``(a, b)`` within the same band
    where ``score[a] > score[b]`` but ``position[a] > position[b]``.

    Parameters
    ----------
    scores:
        A :class:`pandas.Series` mapping item label → numeric score.
        Higher score means the item should appear earlier (lower position).
    penalty:
        Cost added for each violated pair.  Default: ``1.0``.
    """

    scores: pd.Series
    penalty: float = 1.0


# ---------------------------------------------------------------------------
# Cost function builder
# ---------------------------------------------------------------------------

def build_cost_function(
    items: list,
    sieve: Sieve,
    constraints: list,
) -> Callable[[np.ndarray], float]:
    """Compile a scalar cost function for :func:`scipy.optimize.differential_evolution`.

    Precomputes all index lookups and penalty values so the returned callable
    is as fast as possible during optimisation.

    Parameters
    ----------
    items:
        Ordered list of item labels; ``positions[i]`` corresponds to
        ``items[i]``.
    sieve:
        Sieve defining band membership.
    constraints:
        Sequence of :class:`ProximityConstraint` and/or
        :class:`OrderConstraint` objects.

    Returns
    -------
    callable
        ``cost(positions: np.ndarray) -> float``
    """
    item_idx: dict[Any, int] = {item: i for i, item in enumerate(items)}

    # --- proximity groups: (index_array, float penalty) --------------------
    prox_groups: list[tuple[list[int], float]] = []
    for c in constraints:
        if not isinstance(c, ProximityConstraint):
            continue
        for group in c.groups:
            valid = [x for x in group if x in item_idx]
            if len(valid) < 2:
                continue
            n_crossed = sieve.bands_crossed(valid)
            pen = c.penalty(n_crossed)
            prox_groups.append(([item_idx[x] for x in valid], pen))

    # --- order pairs: (idx_a, idx_b, penalty) where a should precede b ----
    order_pairs: list[tuple[int, int, float]] = []
    for c in constraints:
        if not isinstance(c, OrderConstraint):
            continue
        by_band: dict[Any, list[Any]] = {}
        for item in items:
            if item in sieve.bands.index:
                band = sieve.bands[item]
                by_band.setdefault(band, []).append(item)

        for band_items in by_band.values():
            for i in range(len(band_items)):
                for j in range(i + 1, len(band_items)):
                    a, b = band_items[i], band_items[j]
                    sa = float(c.scores.get(a, 0))
                    sb = float(c.scores.get(b, 0))
                    if sa > sb:
                        order_pairs.append((item_idx[a], item_idx[b], c.penalty))

    def cost(positions: np.ndarray) -> float:
        total = 0.0
        for indices, pen in prox_groups:
            pos = positions[indices]
            total += pen * (pos.max() - pos.min())
        for ia, ib, pen in order_pairs:
            if positions[ia] > positions[ib]:
                total += pen
        return total

    return cost


# ---------------------------------------------------------------------------
# Optimiser
# ---------------------------------------------------------------------------

def optimize_order(
    items: list,
    sieve: Sieve,
    constraints: list,
    **de_kwargs: Any,
) -> list:
    """Find an optimal item ordering via differential evolution.

    This function is intentionally free of closures so that it can be
    wrapped by :func:`joblib.Memory.cache` for memoisation.

    Parameters
    ----------
    items:
        Item labels to reorder.
    sieve:
        Sieve defining band membership and position bounds.
    constraints:
        List of :class:`ProximityConstraint` / :class:`OrderConstraint`.
    **de_kwargs:
        Forwarded to :func:`scipy.optimize.differential_evolution`.
        Defaults: ``workers=-1``, ``updating="deferred"``.

    Returns
    -------
    list
        *items* rearranged in optimised order.
    """
    bounds_dict = sieve.position_bounds()
    bounds = [bounds_dict[item] for item in items]
    x0 = np.array([(lo + hi) / 2.0 for lo, hi in bounds], dtype=float)
    cost_fn = build_cost_function(items, sieve, constraints)

    de_params = {"workers": -1, "updating": "deferred"}
    de_params.update(de_kwargs)

    result = differential_evolution(cost_fn, bounds, x0=x0, **de_params)
    return [item for _, item in sorted(zip(result.x, items))]
