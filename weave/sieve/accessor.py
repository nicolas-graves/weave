"""
Pandas accessor registration for weave.sieve.

Importing this module (or the parent package) registers:

* ``pd.Index.sieve``      — :class:`SieveIndexAccessor`
* ``pd.DataFrame.sieve``  — :class:`SieveDataFrameAccessor`
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from .core import Sieve, optimize_order


@pd.api.extensions.register_index_accessor("sieve")
class SieveIndexAccessor:
    """Accessor for proximity-based reordering of a :class:`pandas.Index`.

    Registered as ``index.sieve``.

    Examples
    --------
    >>> import weave
    >>> sieve = weave.Sieve(bands=item_bands, band_order=["low", "mid", "high"])
    >>> new_index = df.index.sieve.reorder(sieve=sieve, constraints=[...])
    >>> df_reordered = df.loc[new_index]
    """

    def __init__(self, pandas_obj: pd.Index) -> None:
        self._obj = pandas_obj

    def reorder(
        self,
        sieve: Sieve,
        constraints: Optional[list] = None,
        cache=None,
        **de_kwargs,
    ) -> pd.Index:
        """Reorder the index by optimising item proximity within a sieve.

        Parameters
        ----------
        sieve:
            The :class:`~weave.sieve.Sieve` defining the band structure.
        constraints:
            List of :class:`~weave.sieve.ProximityConstraint` and/or
            :class:`~weave.sieve.OrderConstraint` objects that build the
            cost function.  Defaults to an empty list (trivial optimisation).
        cache:
            Optional :class:`joblib.Memory` instance.  When provided,
            ``cache.cache(optimize_order)`` is used so that repeated calls
            with identical arguments skip the optimisation.

            .. note::
                All arguments passed to ``optimize_order`` must be picklable.
                In particular, any custom ``penalty`` callable inside a
                :class:`~weave.sieve.ProximityConstraint` must be a named
                function, not a ``lambda``.
        **de_kwargs:
            Forwarded to :func:`scipy.optimize.differential_evolution`.

        Returns
        -------
        pd.Index
            A new index containing the same labels in optimised order.
        """
        if constraints is None:
            constraints = []

        items = self._obj.tolist()
        _optimize = cache.cache(optimize_order) if cache is not None else optimize_order
        ordered = _optimize(items, sieve, constraints, **de_kwargs)
        return pd.Index(ordered, name=self._obj.name)


@pd.api.extensions.register_dataframe_accessor("sieve")
class SieveDataFrameAccessor:
    """Accessor for proximity-based reordering of DataFrame rows or columns.

    Registered as ``df.sieve``.

    Examples
    --------
    >>> import weave
    >>> sieve = weave.Sieve(bands=item_bands, band_order=["a", "b"])
    >>> df_row_sorted    = df.sieve.reorder_index(sieve=sieve, constraints=[...])
    >>> df_column_sorted = df.sieve.reorder_columns(sieve=sieve, constraints=[...])
    """

    def __init__(self, pandas_obj: pd.DataFrame) -> None:
        self._obj = pandas_obj

    def reorder_index(
        self,
        sieve: Sieve,
        constraints: Optional[list] = None,
        cache=None,
        **de_kwargs,
    ) -> pd.DataFrame:
        """Return a copy of the DataFrame with rows in optimised order.

        Parameters mirror :meth:`SieveIndexAccessor.reorder`.
        """
        new_index = self._obj.index.sieve.reorder(
            sieve=sieve, constraints=constraints, cache=cache, **de_kwargs
        )
        return self._obj.loc[new_index]

    def reorder_columns(
        self,
        sieve: Sieve,
        constraints: Optional[list] = None,
        cache=None,
        **de_kwargs,
    ) -> pd.DataFrame:
        """Return a copy of the DataFrame with columns in optimised order.

        Parameters mirror :meth:`SieveIndexAccessor.reorder`.
        """
        new_cols = self._obj.columns.sieve.reorder(
            sieve=sieve, constraints=constraints, cache=cache, **de_kwargs
        )
        return self._obj[new_cols]
