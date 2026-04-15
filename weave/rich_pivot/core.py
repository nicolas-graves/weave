"""
weave.rich_pivot.core — pure-pandas pivot with user-defined cell assembly.

No openpyxl dependency here; this module can be used and tested independently
of any Excel output.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import pandas as pd


def pivot_rich(
    df: pd.DataFrame,
    *,
    index: Sequence[str],
    columns: str,
    values: str,
    cell_func: Callable[[list[Any]], Any],
    categories: Sequence[str] | None = None,
    sort_key: dict[str, dict] | None = None,
    pre_filter: Callable[[pd.DataFrame], pd.Series] | None = None,
) -> pd.DataFrame:
    """Build a pivot DataFrame whose body cells are produced by *cell_func*.

    This is a generalised pivot: instead of reducing values with a fixed
    aggregation (sum, mean…), each cell receives the *list* of raw values
    that fell into its ``(index, column)`` bucket and may return any Python
    object — including :class:`openpyxl.cell.rich_text.CellRichText` for
    formatted Excel output.

    Parameters
    ----------
    df:
        Source data in long form.
    index:
        Column names that become the row identity.
    columns:
        Column whose unique values fan out as pivot columns.
    values:
        Column whose raw values are collected into lists per group and passed
        to *cell_func*.  May contain any Python object.
    cell_func:
        ``(list[Any]) -> Any`` — receives every value that fell into one
        ``(index, column)`` bucket and returns the desired cell content.
        Return ``None`` for a blank cell.
    categories:
        Fixed, ordered list of expected pivot-column values.  Missing
        categories become empty columns (``cell_func([])`` is called);
        extra values in the data are dropped.
    sort_key:
        ``{column_name: {value: sort_rank}}`` — applied via
        :meth:`pandas.Series.map` when sorting the result rows.
    pre_filter:
        Boolean mask applied to *df* before grouping.  Pass
        ``lambda d: ~d["levier"].isin(["Ø", ""])`` to skip sentinel rows.

    Returns
    -------
    pd.DataFrame
        Columns = ``list(index) + categories`` (or discovered column values).
        Body cells contain whatever *cell_func* returned.
    """
    index = list(index)

    # 1. optional row filter
    active = df if pre_filter is None else df.loc[pre_filter(df)].copy()
    if active.empty:
        cols = index + (list(categories) if categories else [])
        return pd.DataFrame(columns=cols)

    # normalise column axis to allow case-insensitive matching
    col_norm = "__pivot_col__"
    active = active.copy()
    active[col_norm] = active[columns].str.strip().str.lower()

    # 2. group → list of raw values per (index, normalised column)
    grouped = (
        active
        .groupby(index + [col_norm])[values]
        .apply(list)
        .reset_index()
    )

    # 3. pivot
    pivoted = grouped.pivot_table(
        index=index,
        columns=col_norm,
        values=values,
        aggfunc="first",
    )

    # reindex to requested categories (or capitalise discovered ones)
    if categories is not None:
        norm_cats = [c.strip().lower() for c in categories]
        pivoted = pivoted.reindex(columns=norm_cats)
        pivoted.columns = list(categories)
    else:
        pivoted.columns = [c.capitalize() for c in pivoted.columns]

    pivoted = pivoted.reset_index()

    # 4. optional sort
    if sort_key:
        def _sort_key(col: pd.Series) -> pd.Series:
            if col.name in sort_key:
                return col.map(sort_key[col.name]).fillna(col)
            return col

        sort_cols = [c for c in index if c in pivoted.columns]
        if sort_cols:
            pivoted = pivoted.sort_values(sort_cols, key=_sort_key)

    # 5. apply cell_func to each body cell
    body_cols = [c for c in pivoted.columns if c not in index]
    for col in body_cols:
        pivoted[col] = pivoted[col].apply(
            lambda v: cell_func(v) if isinstance(v, list) else cell_func([])
        )

    return pivoted.reset_index(drop=True)
