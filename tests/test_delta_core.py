"""Unit tests for weave.delta.core — no openpyxl dependency."""

import numpy as np
import pandas as pd
import pytest
from pandas.io.formats.style import Styler

from weave.delta.core import FrameDelta


# ---------------------------------------------------------------------------
# Structural differences
# ---------------------------------------------------------------------------

class TestFrameDeltaStructural:
    def test_added_rows(self, delta_frames):
        old, new = delta_frames
        d = FrameDelta(new=new, old=old)
        assert "r3" in d.added_rows
        assert "r0" not in d.added_rows
        assert "r1" not in d.added_rows

    def test_removed_rows(self, delta_frames):
        old, new = delta_frames
        d = FrameDelta(new=new, old=old)
        assert "r2" in d.removed_rows
        assert "r0" not in d.removed_rows

    def test_added_cols(self, delta_frames):
        old, new = delta_frames
        d = FrameDelta(new=new, old=old)
        assert "D" in d.added_cols
        assert "A" not in d.added_cols
        assert "B" not in d.added_cols

    def test_removed_cols(self, delta_frames):
        old, new = delta_frames
        d = FrameDelta(new=new, old=old)
        assert "C" in d.removed_cols
        assert "A" not in d.removed_cols
        assert "B" not in d.removed_cols

    def test_no_structural_changes_when_identical(self):
        df = pd.DataFrame({"A": [1.0, 2.0]}, index=["x", "y"])
        d  = FrameDelta(new=df, old=df)
        assert d.added_rows.empty
        assert d.removed_rows.empty
        assert d.added_cols.empty
        assert d.removed_cols.empty

    def test_all_rows_added_when_disjoint(self):
        old = pd.DataFrame({"A": [1.0]}, index=["x"])
        new = pd.DataFrame({"A": [2.0]}, index=["y"])
        d   = FrameDelta(new=new, old=old)
        assert "y" in d.added_rows
        assert "x" in d.removed_rows


# ---------------------------------------------------------------------------
# Value-level diff (changed mask)
# ---------------------------------------------------------------------------

class TestFrameDeltaChanged:
    def test_numeric_beyond_tol_is_changed(self, delta_frames):
        old, new = delta_frames
        d = FrameDelta(new=new, old=old, tol=0.1)
        assert d.changed.loc["r1", "B"]

    def test_numeric_within_tol_not_changed(self, delta_frames):
        old, new = delta_frames
        # B@r1 diff = 0.5; tol = 1.0 → within tolerance
        d = FrameDelta(new=new, old=old, tol=1.0)
        assert not d.changed.loc["r1", "B"]

    def test_identical_col_never_changed(self, delta_frames):
        old, new = delta_frames
        d = FrameDelta(new=new, old=old, tol=0.1)
        # A is identical at r0 and r1 (common rows)
        assert not d.changed["A"].any()

    def test_per_column_tol_high_suppresses_change(self, delta_frames):
        old, new = delta_frames
        d = FrameDelta(new=new, old=old, tol={"B": 1.0})
        assert not d.changed.loc["r1", "B"]

    def test_per_column_tol_low_triggers_change(self, delta_frames):
        old, new = delta_frames
        d = FrameDelta(new=new, old=old, tol={"B": 0.1})
        assert d.changed.loc["r1", "B"]

    def test_per_column_tol_unspecified_defaults_to_zero(self):
        old = pd.DataFrame({"A": [1.0]}, index=["x"])
        new = pd.DataFrame({"A": [1.001]}, index=["x"])
        # dict tol with no "A" key → default 0.0 → any diff = changed
        d = FrameDelta(new=new, old=old, tol={"B": 5.0})
        assert d.changed.loc["x", "A"]

    def test_changed_covers_only_common_rows(self, delta_frames):
        old, new = delta_frames
        d = FrameDelta(new=new, old=old)
        assert "r2" not in d.changed.index   # removed row
        assert "r3" not in d.changed.index   # added row

    def test_changed_covers_only_common_cols(self, delta_frames):
        old, new = delta_frames
        d = FrameDelta(new=new, old=old)
        assert "C" not in d.changed.columns  # removed col
        assert "D" not in d.changed.columns  # added col

    def test_nan_to_value_is_changed(self):
        old = pd.DataFrame({"A": [np.nan]}, index=["x"])
        new = pd.DataFrame({"A": [1.0]}, index=["x"])
        assert FrameDelta(new=new, old=old).changed.loc["x", "A"]

    def test_value_to_nan_is_changed(self):
        old = pd.DataFrame({"A": [1.0]}, index=["x"])
        new = pd.DataFrame({"A": [np.nan]}, index=["x"])
        assert FrameDelta(new=new, old=old).changed.loc["x", "A"]

    def test_nan_to_nan_not_changed(self):
        old = pd.DataFrame({"A": [np.nan]}, index=["x"])
        new = pd.DataFrame({"A": [np.nan]}, index=["x"])
        assert not FrameDelta(new=new, old=old).changed.loc["x", "A"]

    def test_object_column_unchanged(self):
        old = pd.DataFrame({"label": ["a", "b"]}, index=["x", "y"])
        new = pd.DataFrame({"label": ["a", "b"]}, index=["x", "y"])
        assert not FrameDelta(new=new, old=old).changed["label"].any()

    def test_object_column_changed(self):
        old = pd.DataFrame({"label": ["a", "b"]}, index=["x", "y"])
        new = pd.DataFrame({"label": ["a", "c"]}, index=["x", "y"])
        d   = FrameDelta(new=new, old=old)
        assert not d.changed.loc["x", "label"]
        assert     d.changed.loc["y", "label"]

    def test_empty_common_rows_returns_empty_mask(self):
        old = pd.DataFrame({"A": [1.0]}, index=["x"])
        new = pd.DataFrame({"A": [2.0]}, index=["y"])
        d   = FrameDelta(new=new, old=old)
        assert d.changed.empty

    def test_empty_common_cols_returns_empty_mask(self):
        old = pd.DataFrame({"A": [1.0]}, index=["x"])
        new = pd.DataFrame({"B": [2.0]}, index=["x"])
        d   = FrameDelta(new=new, old=old)
        assert d.changed.empty


# ---------------------------------------------------------------------------
# Union frame
# ---------------------------------------------------------------------------

class TestFrameDeltaUnionFrame:
    def test_contains_all_new_rows(self, delta_frames):
        old, new = delta_frames
        union = FrameDelta(new=new, old=old)._union_frame()
        for r in new.index:
            assert r in union.index

    def test_removed_rows_appended_at_end(self, delta_frames):
        old, new = delta_frames
        union = FrameDelta(new=new, old=old)._union_frame()
        assert "r2" in union.index
        new_positions     = [union.index.get_loc(r) for r in new.index]
        removed_positions = [union.index.get_loc("r2")]
        assert max(new_positions) < min(removed_positions)

    def test_contains_removed_columns(self, delta_frames):
        old, new = delta_frames
        union = FrameDelta(new=new, old=old)._union_frame()
        assert "C" in union.columns

    def test_removed_col_filled_from_old_for_common_rows(self, delta_frames):
        old, new = delta_frames
        union = FrameDelta(new=new, old=old)._union_frame()
        assert union.loc["r0", "C"] == old.loc["r0", "C"]
        assert union.loc["r1", "C"] == old.loc["r1", "C"]

    def test_removed_col_nan_for_added_rows(self, delta_frames):
        old, new = delta_frames
        union = FrameDelta(new=new, old=old)._union_frame()
        # r3 is new — C didn't exist for it in old
        assert pd.isna(union.loc["r3", "C"])

    def test_new_col_values_preserved(self, delta_frames):
        old, new = delta_frames
        union = FrameDelta(new=new, old=old)._union_frame()
        assert union.loc["r0", "D"] == new.loc["r0", "D"]

    def test_no_removed_rows_when_none(self):
        df    = pd.DataFrame({"A": [1.0]}, index=["x"])
        union = FrameDelta(new=df, old=df)._union_frame()
        assert list(union.index) == ["x"]

    def test_column_order_new_then_removed(self, delta_frames):
        old, new = delta_frames
        union = FrameDelta(new=new, old=old)._union_frame()
        new_cols     = list(new.columns)
        removed_cols = ["C"]
        # new columns come first
        for nc in new_cols:
            assert union.columns.get_loc(nc) < union.columns.get_loc("C")


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

class TestFrameDeltaStyle:
    def test_returns_styler(self, delta_frames):
        old, new = delta_frames
        assert isinstance(FrameDelta(new=new, old=old).style(), Styler)

    def test_styler_data_is_union_frame_by_default(self, delta_frames):
        old, new = delta_frames
        d      = FrameDelta(new=new, old=old)
        styler = d.style(include_removed=True)
        assert "r2" in styler.data.index   # removed row present
        assert "C"  in styler.data.columns # removed col present

    def test_include_removed_false_omits_removed(self, delta_frames):
        old, new = delta_frames
        d      = FrameDelta(new=new, old=old)
        styler = d.style(include_removed=False)
        assert "r2" not in styler.data.index
        assert "C"  not in styler.data.columns

    def test_changed_cells_receive_changed_props(self, delta_frames):
        old, new = delta_frames
        html = (
            FrameDelta(new=new, old=old, tol=0.1)
            .style(changed_props="background-color: yellow")
            .to_html()
        )
        assert "yellow" in html

    def test_added_rows_receive_added_props(self, delta_frames):
        old, new = delta_frames
        html = (
            FrameDelta(new=new, old=old)
            .style(added_props="background-color: limegreen")
            .to_html()
        )
        assert "limegreen" in html

    def test_removed_rows_receive_removed_props(self, delta_frames):
        old, new = delta_frames
        html = (
            FrameDelta(new=new, old=old)
            .style(removed_props="background-color: salmon")
            .to_html()
        )
        assert "salmon" in html

    def test_removed_rows_absent_when_include_removed_false(self, delta_frames):
        old, new = delta_frames
        html = (
            FrameDelta(new=new, old=old)
            .style(removed_props="background-color: salmon", include_removed=False)
            .to_html()
        )
        # removed row "r2" not in the frame → color never applied
        assert "salmon" not in html

    def test_base_callable_receives_display_frame(self, delta_frames):
        old, new = delta_frames
        received = {}

        def my_base(df: pd.DataFrame):
            received["shape"] = df.shape
            received["index"] = list(df.index)
            return df.style

        FrameDelta(new=new, old=old).style(base=my_base)
        # union frame: 3 new rows + 1 removed = 4 rows
        assert received["shape"][0] == 4
        assert "r2" in received["index"]

    def test_base_callable_not_called_when_none(self, delta_frames):
        """Passing base=None must not raise and must produce a Styler."""
        old, new = delta_frames
        styler = FrameDelta(new=new, old=old).style(base=None)
        assert isinstance(styler, Styler)

    def test_no_changes_returns_styler_without_error(self):
        df     = pd.DataFrame({"A": [1.0, 2.0]}, index=["x", "y"])
        styler = FrameDelta(new=df, old=df).style()
        assert isinstance(styler, Styler)

    def test_custom_props_strings_appear_in_output(self, delta_frames):
        old, new = delta_frames
        html = (
            FrameDelta(new=new, old=old, tol=0.1)
            .style(
                changed_props="color: red",
                added_props="color: blue",
                removed_props="color: green",
            )
            .to_html()
        )
        assert "color: red"   in html
        assert "color: blue"  in html
        assert "color: green" in html
