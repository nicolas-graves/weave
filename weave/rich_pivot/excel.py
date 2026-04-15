"""
weave.rich_pivot.excel — write a (possibly rich-cell) DataFrame to openpyxl.

Depends on openpyxl.  Import this module only when Excel output is needed;
the rest of weave.rich_pivot is openpyxl-free.
"""

from __future__ import annotations

from typing import Callable, Sequence

import pandas as pd
from openpyxl.cell.rich_text import CellRichText
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet


# ---------------------------------------------------------------------------
# Style defaults
# ---------------------------------------------------------------------------

_HEADER_FONT = Font(name="Arial", bold=True, color="FFFFFF", size=10)
_HEADER_FILL = PatternFill("solid", fgColor="4472C4")
_BODY_FONT   = Font(name="Arial", size=10)
_THIN_BORDER = Border(
    left=Side(style="thin",   color="D9D9D9"),
    right=Side(style="thin",  color="D9D9D9"),
    top=Side(style="thin",    color="D9D9D9"),
    bottom=Side(style="thin", color="D9D9D9"),
)


# ---------------------------------------------------------------------------
# write_sheet
# ---------------------------------------------------------------------------

def write_sheet(
    df: pd.DataFrame,
    ws: Worksheet,
    *,
    index_cols: Sequence[str] | None = None,
    row_fill: Callable[[pd.Series], PatternFill | None] | None = None,
    col_widths: dict[str, int | float] | None = None,
    header_font: Font = _HEADER_FONT,
    header_fill: PatternFill = _HEADER_FILL,
    body_font: Font = _BODY_FONT,
    index_font: Font | None = None,
    border: Border = _THIN_BORDER,
    wrap_body: bool = True,
    freeze_after_index: bool = True,
    autofilter: bool = False,
) -> Worksheet:
    """Write a DataFrame (possibly containing :class:`CellRichText` cells) to *ws*.

    Parameters
    ----------
    df:
        As returned by :func:`~weave.rich_pivot.core.pivot_rich` (or any
        DataFrame).
    ws:
        Target openpyxl worksheet — written starting at A1.
    index_cols:
        Columns to treat as "index" (narrower font, no text wrap).
        If *None*, all columns are treated as body.
    row_fill:
        Called once per row to determine background fill.  Return ``None``
        for no fill.
    col_widths:
        Map ``column_name → width``.  Two special keys apply defaults:
        ``"__body__"`` sets a default width for every non-index column;
        ``"__index__"`` does the same for index columns.
    header_font, header_fill, body_font, index_font, border:
        Style objects applied uniformly.
    wrap_body:
        Whether body cells get ``wrap_text=True``.
    freeze_after_index:
        Freeze panes so index columns + header row stay visible while
        scrolling.
    autofilter:
        Add an autofilter dropdown to the header row.

    Returns
    -------
    Worksheet
        The same *ws*, for optional chaining.
    """
    if df.empty:
        return ws

    columns = list(df.columns)
    index_set = set(index_cols or [])

    if index_font is None:
        index_font = Font(
            name=body_font.name,
            size=max((body_font.size or 10) - 2, 7),
            italic=True,
        )

    # ── header row ──────────────────────────────────────────────────────────
    for c, name in enumerate(columns, 1):
        cell = ws.cell(row=1, column=c, value=name)
        cell.font      = header_font
        cell.fill      = header_fill
        cell.alignment = Alignment(horizontal="center", wrap_text=False)
        cell.border    = border

    # ── body rows ───────────────────────────────────────────────────────────
    for r, (_, row) in enumerate(df.iterrows(), start=2):
        fill = row_fill(row) if row_fill else None

        for c, col_name in enumerate(columns, 1):
            val  = row[col_name]
            cell = ws.cell(row=r, column=c)

            if isinstance(val, CellRichText):
                cell.value = val
            elif pd.isna(val):
                cell.value = ""
            else:
                cell.value = val

            is_index       = col_name in index_set
            cell.font      = index_font if is_index else body_font
            cell.border    = border
            cell.alignment = Alignment(
                vertical="top",
                wrap_text=(not is_index and wrap_body),
            )
            if fill:
                cell.fill = fill

    # ── column widths ────────────────────────────────────────────────────────
    widths = dict(col_widths or {})
    default_body  = widths.pop("__body__",  None)
    default_index = widths.pop("__index__", None)

    for c, name in enumerate(columns, 1):
        letter = get_column_letter(c)
        if name in widths:
            ws.column_dimensions[letter].width = widths[name]
        elif name in index_set and default_index is not None:
            ws.column_dimensions[letter].width = default_index
        elif name not in index_set and default_body is not None:
            ws.column_dimensions[letter].width = default_body

    # ── freeze panes / autofilter ────────────────────────────────────────────
    if freeze_after_index and index_set:
        n_idx = sum(1 for col in columns if col in index_set)
        ws.freeze_panes = f"{get_column_letter(n_idx + 1)}2"
    elif freeze_after_index:
        ws.freeze_panes = "A2"

    if autofilter:
        ws.auto_filter.ref = ws.dimensions

    return ws


# backward-compatible alias
write_rich_df = write_sheet
