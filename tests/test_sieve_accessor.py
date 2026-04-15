"""Integration tests for the .sieve pandas accessor (Index and DataFrame)."""

import pandas as pd
import pytest

import weave  # registers the accessor
from weave.sieve.core import OrderConstraint, ProximityConstraint, Sieve


DE_OPTS = dict(seed=42, workers=1)


# ---------------------------------------------------------------------------
# Index accessor
# ---------------------------------------------------------------------------

class TestSieveIndexAccessor:
    def test_returns_index(self, sample_sieve):
        idx = pd.Index(["alpha", "beta", "gamma", "delta", "eps", "zeta"])
        result = idx.sieve.reorder(sieve=sample_sieve, **DE_OPTS)
        assert isinstance(result, pd.Index)

    def test_preserves_all_labels(self, sample_sieve):
        idx = pd.Index(["alpha", "beta", "gamma", "delta", "eps", "zeta"])
        result = idx.sieve.reorder(sieve=sample_sieve, **DE_OPTS)
        assert set(result) == set(idx)

    def test_preserves_index_name(self, sample_sieve):
        idx = pd.Index(["alpha", "beta", "gamma", "delta", "eps", "zeta"],
                       name="items")
        result = idx.sieve.reorder(sieve=sample_sieve, **DE_OPTS)
        assert result.name == "items"

    def test_band_order_respected(self, sample_sieve):
        idx = pd.Index(["zeta", "gamma", "alpha", "eps", "beta", "delta"])
        result = idx.sieve.reorder(sieve=sample_sieve, **DE_OPTS)
        lo_pos  = [result.tolist().index(x) for x in ["alpha", "beta"]]
        mid_pos = [result.tolist().index(x) for x in ["gamma", "delta"]]
        hi_pos  = [result.tolist().index(x) for x in ["eps",   "zeta"]]
        assert max(lo_pos)  < min(mid_pos)
        assert max(mid_pos) < min(hi_pos)

    def test_empty_constraints_still_valid(self, sample_sieve):
        idx = pd.Index(["alpha", "beta", "gamma", "delta", "eps", "zeta"])
        result = idx.sieve.reorder(sieve=sample_sieve, constraints=[], **DE_OPTS)
        assert set(result) == set(idx)


# ---------------------------------------------------------------------------
# DataFrame.sieve.reorder_index
# ---------------------------------------------------------------------------

class TestSieveDataFrameReorderIndex:
    def _make_df(self):
        idx = pd.Index(["alpha", "beta", "gamma", "delta", "eps", "zeta"],
                       name="item")
        return pd.DataFrame({"value": range(6)}, index=idx)

    def test_returns_dataframe(self, sample_sieve):
        df = self._make_df()
        result = df.sieve.reorder_index(sieve=sample_sieve, **DE_OPTS)
        assert isinstance(result, pd.DataFrame)

    def test_same_shape(self, sample_sieve):
        df = self._make_df()
        result = df.sieve.reorder_index(sieve=sample_sieve, **DE_OPTS)
        assert result.shape == df.shape

    def test_values_preserved(self, sample_sieve):
        df = self._make_df()
        result = df.sieve.reorder_index(sieve=sample_sieve, **DE_OPTS)
        # Values travel with their index labels
        for label in df.index:
            assert result.loc[label, "value"] == df.loc[label, "value"]

    def test_band_order_respected(self, sample_sieve):
        df = self._make_df()
        result = df.sieve.reorder_index(sieve=sample_sieve, **DE_OPTS)
        labels = result.index.tolist()
        lo_pos  = [labels.index(x) for x in ["alpha", "beta"]]
        mid_pos = [labels.index(x) for x in ["gamma", "delta"]]
        hi_pos  = [labels.index(x) for x in ["eps",   "zeta"]]
        assert max(lo_pos)  < min(mid_pos)
        assert max(mid_pos) < min(hi_pos)


# ---------------------------------------------------------------------------
# DataFrame.sieve.reorder_columns
# ---------------------------------------------------------------------------

class TestSieveDataFrameReorderColumns:
    def _make_df(self):
        sieve = Sieve(
            bands=pd.Series({"c1": "lo", "c2": "lo", "c3": "hi"}),
            band_order=["lo", "hi"],
        )
        df = pd.DataFrame({"c3": [10], "c1": [20], "c2": [30]})
        return df, sieve

    def test_returns_dataframe(self):
        df, sieve = self._make_df()
        result = df.sieve.reorder_columns(sieve=sieve, **DE_OPTS)
        assert isinstance(result, pd.DataFrame)

    def test_all_columns_present(self):
        df, sieve = self._make_df()
        result = df.sieve.reorder_columns(sieve=sieve, **DE_OPTS)
        assert set(result.columns) == {"c1", "c2", "c3"}

    def test_band_order_respected(self):
        df, sieve = self._make_df()
        result = df.sieve.reorder_columns(sieve=sieve, **DE_OPTS)
        cols = result.columns.tolist()
        lo_pos = [cols.index(c) for c in ["c1", "c2"]]
        hi_pos = [cols.index("c3")]
        assert max(lo_pos) < min(hi_pos)
