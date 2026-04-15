"""
Pandas DataFrame accessor for weave.rich_pivot.

Importing this module (or the parent package) registers:

* ``pd.DataFrame.rich_pivot`` — :class:`RichPivotAccessor`
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import pandas as pd

from .core import pivot_rich


@pd.api.extensions.register_dataframe_accessor("rich_pivot")
class RichPivotAccessor:
    """Accessor for pivot-with-rich-cells and Excel output on a DataFrame.

    Registered as ``df.rich_pivot``.

    The typical workflow is::

        import weave

        df_pivot = (
            df.rich_pivot
              .build(
                  index=["colour", "approach"],
                  columns="category",
                  values="entry",
                  cell_func=my_rich_builder,
                  categories=["A", "B", "C"],
              )
        )

        # optional: write to Excel
        df_pivot.rich_pivot.write_sheet(
            ws,
            index_cols=["colour", "approach"],
            col_widths={"__index__": 14, "__body__": 38},
        )
    """

    def __init__(self, pandas_obj: pd.DataFrame) -> None:
        self._obj = pandas_obj

    # ── build ────────────────────────────────────────────────────────────────

    def build(
        self,
        *,
        index: Sequence[str],
        columns: str,
        values: str,
        cell_func: Callable[[list[Any]], Any],
        categories: Optional[Sequence[str]] = None,
        sort_key: Optional[dict[str, dict]] = None,
        pre_filter: Optional[Callable[[pd.DataFrame], pd.Series]] = None,
    ) -> pd.DataFrame:
        """Pivot the DataFrame with user-defined cell assembly.

        Returns a new DataFrame — the ``rich_pivot`` accessor is available on
        it too, so you can chain ``.rich_pivot.write_sheet(ws, ...)``
        immediately.

        Parameters mirror :func:`~weave.rich_pivot.core.pivot_rich`.
        """
        return pivot_rich(
            self._obj,
            index=index,
            columns=columns,
            values=values,
            cell_func=cell_func,
            categories=categories,
            sort_key=sort_key,
            pre_filter=pre_filter,
        )

    # ── write_sheet ──────────────────────────────────────────────────────────

    def write_sheet(self, ws, **kwargs):
        """Write this DataFrame to an openpyxl Worksheet.

        openpyxl is imported lazily so that ``weave`` can be used without it
        when Excel output is not needed.

        Parameters mirror :func:`~weave.rich_pivot.excel.write_sheet`.

        Returns
        -------
        Worksheet
            The same *ws*, for optional chaining.
        """
        from .excel import write_sheet
        return write_sheet(self._obj, ws, **kwargs)
