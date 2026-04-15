"""Integration tests for the .delta pandas accessor."""

import pandas as pd
import pytest
from pandas.io.formats.style import Styler

import weave  # registers the accessor
from weave.delta.core import FrameDelta


# ---------------------------------------------------------------------------
# DeltaAccessor.compare
# ---------------------------------------------------------------------------

class TestDeltaAccessorCompare:
    def test_returns_frame_delta(self, delta_frames):
        old, new = delta_frames
        result = new.delta.compare(old)
        assert isinstance(result, FrameDelta)

    def test_new_is_caller(self, delta_frames):
        old, new = delta_frames
        result = new.delta.compare(old)
        pd.testing.assert_frame_equal(result.new, new)

    def test_old_is_argument(self, delta_frames):
        old, new = delta_frames
        result = new.delta.compare(old)
        pd.testing.assert_frame_equal(result.old, old)

    def test_default_tol(self, delta_frames):
        old, new = delta_frames
        result = new.delta.compare(old)
        assert result.tol == pytest.approx(0.1)

    def test_scalar_tol_forwarded(self, delta_frames):
        old, new = delta_frames
        result = new.delta.compare(old, tol=5.0)
        assert result.tol == pytest.approx(5.0)

    def test_dict_tol_forwarded(self, delta_frames):
        old, new = delta_frames
        tol_map = {"A": 0.5, "B": 2.0}
        result  = new.delta.compare(old, tol=tol_map)
        assert result.tol == tol_map

    def test_asymmetric_direction(self, delta_frames):
        """new.delta.compare(old) and old.delta.compare(new) swap added/removed."""
        old, new = delta_frames
        forward  = new.delta.compare(old)
        backward = old.delta.compare(new)
        assert set(forward.added_rows)   == set(backward.removed_rows)
        assert set(forward.removed_rows) == set(backward.added_rows)


# ---------------------------------------------------------------------------
# End-to-end: accessor → style → Styler
# ---------------------------------------------------------------------------

class TestDeltaAccessorStyle:
    def test_style_returns_styler(self, delta_frames):
        old, new = delta_frames
        styler = new.delta.compare(old).style()
        assert isinstance(styler, Styler)

    def test_changed_cells_highlighted(self, delta_frames):
        old, new = delta_frames
        html = (
            new.delta.compare(old, tol=0.1)
            .style(changed_props="background-color: yellow")
            .to_html()
        )
        assert "yellow" in html

    def test_styler_wraps_union_frame(self, delta_frames):
        old, new = delta_frames
        styler = new.delta.compare(old).style()
        # removed row "r2" should be visible in the diff sheet
        assert "r2" in styler.data.index

    def test_identical_frames_no_highlights(self):
        df  = pd.DataFrame({"X": [1.0, 2.0]}, index=["a", "b"])
        html = df.delta.compare(df).style(changed_props="background-color: yellow").to_html()
        assert "yellow" not in html
