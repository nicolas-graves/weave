"""Tests for weave.rich_pivot.excel — uses in-memory openpyxl workbooks."""

import numpy as np
import pandas as pd
import pytest
from openpyxl import Workbook
from openpyxl.cell.rich_text import CellRichText, TextBlock
from openpyxl.cell.text import InlineFont
from openpyxl.styles import PatternFill
from openpyxl.utils import get_column_letter

import weave  # registers accessor
from weave.rich_pivot.excel import write_sheet


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def ws():
    """Fresh in-memory worksheet."""
    return Workbook().active


@pytest.fixture
def simple_df():
    return pd.DataFrame({
        "idx":  ["row1", "row2"],
        "body": ["hello", "world"],
    })


# ---------------------------------------------------------------------------
# header row
# ---------------------------------------------------------------------------

class TestWriteSheetHeaders:
    def test_header_values(self, simple_df, ws):
        write_sheet(simple_df, ws, index_cols=["idx"])
        assert ws.cell(1, 1).value == "idx"
        assert ws.cell(1, 2).value == "body"

    def test_header_row_count(self, simple_df, ws):
        write_sheet(simple_df, ws)
        # header in row 1, data rows start at 2
        assert ws.cell(1, 1).value is not None


# ---------------------------------------------------------------------------
# body values
# ---------------------------------------------------------------------------

class TestWriteSheetBody:
    def test_scalar_values(self, simple_df, ws):
        write_sheet(simple_df, ws)
        assert ws.cell(2, 1).value == "row1"
        assert ws.cell(2, 2).value == "hello"
        assert ws.cell(3, 1).value == "row2"
        assert ws.cell(3, 2).value == "world"

    def test_nan_written_as_empty_string(self, ws):
        df = pd.DataFrame({"a": ["x", np.nan, None]})
        write_sheet(df, ws)
        assert ws.cell(3, 1).value == ""
        assert ws.cell(4, 1).value == ""

    def test_rich_text_cell_written_directly(self, ws):
        font = InlineFont(rFont="Arial", sz=10)
        rich = CellRichText(TextBlock(font, "hello rich"))
        df = pd.DataFrame({"col": [rich]})
        write_sheet(df, ws)
        assert isinstance(ws.cell(2, 1).value, CellRichText)


# ---------------------------------------------------------------------------
# empty DataFrame
# ---------------------------------------------------------------------------

class TestWriteSheetEmpty:
    def test_empty_df_writes_nothing(self, ws):
        write_sheet(pd.DataFrame({"a": pd.Series([], dtype=str)}), ws)
        assert ws.cell(1, 1).value is None

    def test_empty_df_returns_ws(self, ws):
        result = write_sheet(pd.DataFrame({"a": pd.Series([], dtype=str)}), ws)
        assert result is ws


# ---------------------------------------------------------------------------
# freeze panes
# ---------------------------------------------------------------------------

class TestWriteSheetFreezePanes:
    def test_freeze_after_one_index_col(self, simple_df, ws):
        write_sheet(simple_df, ws, index_cols=["idx"], freeze_after_index=True)
        assert ws.freeze_panes == "B2"

    def test_freeze_with_no_index_cols(self, simple_df, ws):
        write_sheet(simple_df, ws, freeze_after_index=True)
        assert ws.freeze_panes == "A2"

    def test_no_freeze(self, simple_df, ws):
        write_sheet(simple_df, ws, freeze_after_index=False)
        assert ws.freeze_panes is None

    def test_freeze_after_two_index_cols(self, ws):
        df = pd.DataFrame({"a": ["x"], "b": ["y"], "val": [1]})
        write_sheet(df, ws, index_cols=["a", "b"], freeze_after_index=True)
        assert ws.freeze_panes == "C2"


# ---------------------------------------------------------------------------
# column widths
# ---------------------------------------------------------------------------

class TestWriteSheetColWidths:
    def test_explicit_column_width(self, simple_df, ws):
        write_sheet(simple_df, ws, col_widths={"idx": 20})
        assert ws.column_dimensions["A"].width == 20

    def test_index_default_width(self, simple_df, ws):
        write_sheet(simple_df, ws, index_cols=["idx"],
                    col_widths={"__index__": 12, "__body__": 35})
        assert ws.column_dimensions["A"].width == 12
        assert ws.column_dimensions["B"].width == 35

    def test_explicit_overrides_default(self, simple_df, ws):
        write_sheet(simple_df, ws, index_cols=["idx"],
                    col_widths={"__index__": 12, "idx": 99})
        assert ws.column_dimensions["A"].width == 99


# ---------------------------------------------------------------------------
# autofilter
# ---------------------------------------------------------------------------

class TestWriteSheetAutofilter:
    def test_autofilter_set(self, simple_df, ws):
        write_sheet(simple_df, ws, autofilter=True)
        assert ws.auto_filter.ref is not None

    def test_no_autofilter_by_default(self, simple_df, ws):
        write_sheet(simple_df, ws)
        assert not ws.auto_filter.ref


# ---------------------------------------------------------------------------
# row_fill
# ---------------------------------------------------------------------------

class TestWriteSheetRowFill:
    def test_fill_applied_to_all_cells_in_row(self, simple_df, ws):
        red = PatternFill("solid", fgColor="FFFF0000")
        write_sheet(simple_df, ws, row_fill=lambda row: red)
        # openpyxl stores RGB with an alpha prefix "FF"
        assert ws.cell(2, 1).fill.fgColor.rgb == "FFFF0000"
        assert ws.cell(2, 2).fill.fgColor.rgb == "FFFF0000"

    def test_none_fill_skipped(self, simple_df, ws):
        write_sheet(simple_df, ws, row_fill=lambda row: None)
        # default fill is None / no fill — just check no error raised
        assert ws.cell(2, 1).value == "row1"


# ---------------------------------------------------------------------------
# return value and chaining
# ---------------------------------------------------------------------------

class TestWriteSheetReturn:
    def test_returns_same_worksheet(self, simple_df, ws):
        result = write_sheet(simple_df, ws)
        assert result is ws


# ---------------------------------------------------------------------------
# accessor .write_sheet
# ---------------------------------------------------------------------------

class TestRichPivotAccessorWriteSheet:
    def test_accessor_write_sheet(self, simple_df, ws):
        result_ws = simple_df.rich_pivot.write_sheet(ws, index_cols=["idx"])
        assert result_ws is ws
        assert ws.cell(1, 1).value == "idx"
        assert ws.cell(2, 1).value == "row1"

    def test_accessor_chaining(self, long_df, ws):
        """build() followed by write_sheet() on the same accessor."""
        from weave.rich_pivot.core import pivot_rich

        df_pivot = long_df.rich_pivot.build(
            index=["group"],
            columns="category",
            values="value",
            cell_func=lambda items: "|".join(str(i) for i in items),
            categories=["X", "Y"],
        )
        result_ws = df_pivot.rich_pivot.write_sheet(
            ws,
            index_cols=["group"],
            freeze_after_index=True,
        )
        assert result_ws is ws
        assert ws.cell(1, 1).value == "group"
        assert ws.freeze_panes == "B2"
