"""
weave.delta.core — detect and visualise differences between two DataFrames.

No openpyxl dependency.  Styling is produced via :class:`pandas.Styler` so
any :class:`FrameDelta`-produced Styler can be passed straight to
``.to_excel(writer, sheet_name)`` without further wiring.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Callable

import numpy as np
import pandas as pd


def _tol_for(col: str, tol: float | dict[str, float]) -> float:
    """Return the tolerance to apply when comparing *col*."""
    if isinstance(tol, dict):
        return float(tol.get(col, 0.0))
    return float(tol)


@dataclass
class FrameDelta:
    """Differences between two DataFrames with pandas Styler output.

    *new* is the current state; *old* is the reference state.  All
    comparisons and style computations are lazy and cached on first access.

    Parameters
    ----------
    new:
        The current (updated) DataFrame.
    old:
        The reference (previous) DataFrame.
    tol:
        Numerical tolerance for value comparisons.  A scalar applies to
        every numeric column uniformly; a ``dict[column_name, tolerance]``
        sets per-column tolerances — columns absent from the dict default
        to ``0.0``.
    """

    new: pd.DataFrame
    old: pd.DataFrame
    tol: float | dict[str, float] = 1e-1

    # ── structural differences ───────────────────────────────────────────────

    @cached_property
    def added_rows(self) -> pd.Index:
        """Index labels present in *new* but absent from *old*."""
        return self.new.index.difference(self.old.index)

    @cached_property
    def removed_rows(self) -> pd.Index:
        """Index labels present in *old* but absent from *new*."""
        return self.old.index.difference(self.new.index)

    @cached_property
    def added_cols(self) -> pd.Index:
        """Column labels present in *new* but absent from *old*."""
        return self.new.columns.difference(self.old.columns)

    @cached_property
    def removed_cols(self) -> pd.Index:
        """Column labels present in *old* but absent from *new*."""
        return self.old.columns.difference(self.new.columns)

    # ── value-level diff ─────────────────────────────────────────────────────

    @cached_property
    def changed(self) -> pd.DataFrame:
        """Boolean mask over common (index × columns): ``True`` where changed.

        A cell is marked ``True`` when:

        * Exactly one side is ``NaN`` (regardless of *tol*), or
        * Both sides are numeric and ``|new − old| > tol``, or
        * Both sides are non-numeric and ``new != old``.

        Cells where **both** sides are ``NaN`` are **not** considered changed.
        Only rows and columns present in **both** frames appear in this mask.
        """
        common_rows = self.new.index.intersection(self.old.index)
        common_cols = self.new.columns.intersection(self.old.columns)

        if common_rows.empty or common_cols.empty:
            return pd.DataFrame(False, index=common_rows, columns=common_cols)

        n = self.new.loc[common_rows, common_cols]
        o = self.old.loc[common_rows, common_cols]
        mask = pd.DataFrame(False, index=common_rows, columns=common_cols)

        for col in common_cols:
            nc, oc = n[col], o[col]
            both_na = nc.isna() & oc.isna()
            one_na  = nc.isna() ^ oc.isna()

            if pd.api.types.is_numeric_dtype(nc) and pd.api.types.is_numeric_dtype(oc):
                col_tol      = _tol_for(col, self.tol)
                numeric_diff = (nc - oc).abs()
                mask[col]    = one_na | (~both_na & (numeric_diff > col_tol))
            else:
                mask[col] = one_na | (~both_na & (nc != oc))

        return mask

    # ── display frame ────────────────────────────────────────────────────────

    def _union_frame(self) -> pd.DataFrame:
        """Combine *new* with removed rows and columns from *old*.

        * Removed columns are appended after *new*'s own columns; their
          values for rows common to both frames are filled from *old*.
        * Removed rows are appended at the bottom in their original *old* order.
        """
        all_cols = list(self.new.columns) + list(self.removed_cols)
        df = self.new.copy()

        if not self.removed_cols.empty:
            common_rows = self.new.index.intersection(self.old.index)
            for col in self.removed_cols:
                df[col] = pd.NA
                if not common_rows.empty:
                    df.loc[common_rows, col] = self.old.loc[common_rows, col]

        if not self.removed_rows.empty:
            removed_part = self.old.loc[self.removed_rows].reindex(columns=all_cols)
            df = pd.concat([df, removed_part])

        return df

    # ── styling ──────────────────────────────────────────────────────────────

    def style(
        self,
        base: Callable[[pd.DataFrame], pd.Styler] | None = None,
        *,
        changed_props: str = "background-color: yellow",
        added_props: str = "background-color: #90EE90",
        removed_props: str = "background-color: #FF9999",
        include_removed: bool = True,
    ) -> pd.Styler:
        """Return a :class:`pandas.Styler` with diff highlights applied.

        Parameters
        ----------
        base:
            Optional ``(df: pd.DataFrame) -> pd.Styler`` factory.  It
            receives the display frame (new data plus, when
            *include_removed* is ``True``, removed rows and columns) and
            should return a pre-styled :class:`~pandas.Styler`.  Diff
            highlights are layered on top.  Pass ``None`` for a plain base.
        changed_props:
            CSS applied to cells whose numeric value shifted beyond *tol*,
            or whose object value differs between the two frames.
        added_props:
            CSS applied to rows and columns present in *new* but not *old*.
        removed_props:
            CSS applied to rows and columns present in *old* but not *new*.
        include_removed:
            When ``True`` (default) removed rows and columns are appended to
            the display frame and styled with *removed_props*.

        Returns
        -------
        pandas.Styler
            Ready for ``.to_excel(writer, sheet_name)`` or ``.to_html()``.

        Notes
        -----
        Priority (highest wins when multiple rules touch the same cell):
        changed > added rows/cols > removed rows/cols.  In practice these
        regions do not overlap — changed only covers common rows/cols, added
        and removed are structurally disjoint — so priority only matters at
        the corner where an added row meets an added column (both get
        *added_props*) or a removed row meets a removed column (both get
        *removed_props*).
        """
        display_df = self._union_frame() if include_removed else self.new
        styler     = base(display_df) if base is not None else display_df.style

        # Capture everything needed by the inner function now so that the
        # closure does not hold a reference to the whole FrameDelta.
        changed_df   = self.changed
        added_rows   = self.added_rows
        removed_rows = self.removed_rows
        added_cols   = self.added_cols
        removed_cols = self.removed_cols
        _include     = include_removed

        def _apply_diff(df: pd.DataFrame) -> pd.DataFrame:
            styles = np.full(df.shape, "", dtype=object)

            # removed (lowest priority — applied first so higher-priority
            # rules can overwrite)
            if _include:
                rem_col = df.columns.isin(removed_cols)[np.newaxis, :]
                styles  = np.where(rem_col, removed_props, styles)

                rem_row = df.index.isin(removed_rows)[:, np.newaxis]
                styles  = np.where(rem_row, removed_props, styles)

            # added
            add_col = df.columns.isin(added_cols)[np.newaxis, :]
            styles  = np.where(add_col, added_props, styles)

            add_row = df.index.isin(added_rows)[:, np.newaxis]
            styles  = np.where(add_row, added_props, styles)

            # changed cells (highest priority — applied last)
            if not changed_df.empty:
                c      = changed_df.reindex(
                    index=df.index, columns=df.columns, fill_value=False
                )
                styles = np.where(c.values, changed_props, styles)

            return pd.DataFrame(styles, index=df.index, columns=df.columns)

        return styler.apply(_apply_diff, axis=None)
