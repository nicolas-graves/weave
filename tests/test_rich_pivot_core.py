"""Unit tests for weave.rich_pivot.core — no openpyxl dependency."""

import pandas as pd
import pytest

from weave.rich_pivot.core import pivot_rich


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def join_cell(items: list) -> str:
    """Simple cell_func: join values with '|', empty list → ''."""
    return "|".join(str(i) for i in items)


# ---------------------------------------------------------------------------
# Basic pivot shape and content
# ---------------------------------------------------------------------------

class TestPivotRichBasic:
    def test_index_columns_present(self, long_df):
        result = pivot_rich(long_df, index=["group"], columns="category",
                            values="value", cell_func=join_cell)
        assert "group" in result.columns
        # category values should appear as columns (capitalised)
        assert "X" in result.columns
        assert "Y" in result.columns

    def test_row_count(self, long_df):
        result = pivot_rich(long_df, index=["group"], columns="category",
                            values="value", cell_func=join_cell)
        assert len(result) == 2  # groups "a" and "b"

    def test_cell_func_called_with_list(self, long_df):
        received = []

        def capture(items):
            received.append(items)
            return str(items)

        pivot_rich(long_df, index=["group"], columns="category",
                   values="value", cell_func=capture)
        assert all(isinstance(x, list) for x in received)

    def test_multiple_values_collected(self, long_df):
        # group "a", category "X" has values v1 and v5
        result = pivot_rich(long_df, index=["group"], columns="category",
                            values="value", cell_func=join_cell)
        row_a = result.loc[result["group"] == "a", "X"].iloc[0]
        assert "v1" in row_a
        assert "v5" in row_a

    def test_returns_dataframe(self, long_df):
        result = pivot_rich(long_df, index=["group"], columns="category",
                            values="value", cell_func=join_cell)
        assert isinstance(result, pd.DataFrame)


# ---------------------------------------------------------------------------
# categories
# ---------------------------------------------------------------------------

class TestPivotRichCategories:
    def test_fixed_columns_order(self, long_df):
        result = pivot_rich(long_df, index=["group"], columns="category",
                            values="value", cell_func=join_cell,
                            categories=["Y", "X"])
        assert list(result.columns) == ["group", "Y", "X"]

    def test_missing_category_becomes_empty_column(self, long_df):
        result = pivot_rich(long_df, index=["group"], columns="category",
                            values="value", cell_func=join_cell,
                            categories=["X", "Y", "Z"])
        assert "Z" in result.columns
        z_vals = result["Z"].tolist()
        # cell_func([]) is called for missing entries
        assert all(v == join_cell([]) for v in z_vals)

    def test_extra_category_values_dropped(self, long_df):
        result = pivot_rich(long_df, index=["group"], columns="category",
                            values="value", cell_func=join_cell,
                            categories=["X"])
        assert "Y" not in result.columns

    def test_without_categories_uses_discovered_values(self, long_df):
        result = pivot_rich(long_df, index=["group"], columns="category",
                            values="value", cell_func=join_cell)
        assert set(result.columns) == {"group", "X", "Y"}


# ---------------------------------------------------------------------------
# pre_filter
# ---------------------------------------------------------------------------

class TestPivotRichPreFilter:
    def test_filter_reduces_rows(self, long_df):
        result = pivot_rich(long_df, index=["group"], columns="category",
                            values="value", cell_func=join_cell,
                            pre_filter=lambda d: d["group"] == "a")
        assert set(result["group"].tolist()) == {"a"}

    def test_filter_all_rows_returns_empty(self, long_df):
        result = pivot_rich(long_df, index=["group"], columns="category",
                            values="value", cell_func=join_cell,
                            pre_filter=lambda d: d["group"] == "MISSING")
        assert result.empty

    def test_empty_result_has_correct_columns(self, long_df):
        result = pivot_rich(long_df, index=["group"], columns="category",
                            values="value", cell_func=join_cell,
                            categories=["X", "Y"],
                            pre_filter=lambda d: d["group"] == "MISSING")
        assert list(result.columns) == ["group", "X", "Y"]


# ---------------------------------------------------------------------------
# sort_key
# ---------------------------------------------------------------------------

class TestPivotRichSortKey:
    def test_sort_reverses_natural_order(self, long_df):
        result = pivot_rich(long_df, index=["group"], columns="category",
                            values="value", cell_func=join_cell,
                            sort_key={"group": {"a": 1, "b": 0}})
        assert result["group"].iloc[0] == "b"
        assert result["group"].iloc[1] == "a"


# ---------------------------------------------------------------------------
# cell_func edge cases
# ---------------------------------------------------------------------------

class TestPivotRichCellFunc:
    def test_cell_func_returning_none(self, long_df):
        result = pivot_rich(long_df, index=["group"], columns="category",
                            values="value", cell_func=lambda _: None)
        body_cols = [c for c in result.columns if c != "group"]
        for col in body_cols:
            assert result[col].isna().all()

    def test_cell_func_returning_arbitrary_object(self, long_df):
        result = pivot_rich(long_df, index=["group"], columns="category",
                            values="value", cell_func=lambda items: {"count": len(items)})
        row_a_x = result.loc[result["group"] == "a", "X"].iloc[0]
        assert isinstance(row_a_x, dict)
        assert row_a_x["count"] == 2   # v1 and v5


# ---------------------------------------------------------------------------
# Accessor mirror
# ---------------------------------------------------------------------------

class TestRichPivotAccessor:
    def test_build_matches_direct_call(self, long_df):
        import weave  # registers accessor
        direct = pivot_rich(long_df, index=["group"], columns="category",
                            values="value", cell_func=join_cell,
                            categories=["X", "Y"])
        via_accessor = long_df.rich_pivot.build(
            index=["group"], columns="category",
            values="value", cell_func=join_cell,
            categories=["X", "Y"],
        )
        pd.testing.assert_frame_equal(direct, via_accessor)
