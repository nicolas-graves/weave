"""
Pandas DataFrame accessor for weave.delta.

Importing this module (or the parent package) registers:

* ``pd.DataFrame.delta`` — :class:`DeltaAccessor`
"""

from __future__ import annotations

import pandas as pd

from .core import FrameDelta


@pd.api.extensions.register_dataframe_accessor("delta")
class DeltaAccessor:
    """Accessor for comparing two DataFrames and visualising their differences.

    Registered as ``df.delta``.

    Typical usage::

        import weave

        delta  = new_df.delta.compare(old_df, tol=0.1)
        styler = delta.style()
        styler.to_excel(writer, "step_n")

    Or with a domain-specific base styling::

        delta  = new_df.delta.compare(old_df)
        styler = delta.style(base=lambda df: df.style.apply(my_row_colors, axis=1))
        styler.to_excel(writer, "step_n")
    """

    def __init__(self, pandas_obj: pd.DataFrame) -> None:
        self._obj = pandas_obj

    def compare(
        self,
        other: pd.DataFrame,
        tol: float | dict[str, float] = 1e-1,
    ) -> FrameDelta:
        """Return a :class:`~weave.delta.core.FrameDelta` with *self* as *new*.

        Parameters
        ----------
        other:
            The reference (previous) DataFrame — treated as *old*.
        tol:
            Numerical tolerance for value comparisons.  A scalar applies to
            all numeric columns uniformly; a ``dict[column_name, tolerance]``
            sets per-column tolerances (absent columns default to ``0.0``).

        Returns
        -------
        FrameDelta
        """
        return FrameDelta(new=self._obj, old=other, tol=tol)
