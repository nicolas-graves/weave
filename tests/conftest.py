"""Shared fixtures for the weave test suite."""

import pandas as pd
import pytest

import weave
from weave.sieve.core import Sieve


@pytest.fixture
def delta_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A (old, new) pair exercising every diff category.

    Changes from old → new
    ----------------------
    * r2  removed  (in old, absent from new)
    * r3  added    (in new, absent from old)
    * C   removed column
    * D   added column
    * B@r1 changed: 20.0 → 20.5  (Δ = 0.5, beyond default tol = 0.1)
    * A   identical everywhere (no change)
    """
    old = pd.DataFrame(
        {
            "A": [1.0, 2.0, 3.0],
            "B": [10.0, 20.0, 30.0],
            "C": ["x", "y", "z"],
        },
        index=["r0", "r1", "r2"],
    )
    new = pd.DataFrame(
        {
            "A": [1.0, 2.0, 4.0],
            "B": [10.0, 20.5, 30.0],
            "D": [100, 200, 300],
        },
        index=["r0", "r1", "r3"],
    )
    return old, new


@pytest.fixture
def sample_sieve() -> Sieve:
    """A 3-band sieve with 2 items per band."""
    bands = pd.Series({
        "alpha": "low",
        "beta":  "low",
        "gamma": "mid",
        "delta": "mid",
        "eps":   "high",
        "zeta":  "high",
    })
    return Sieve(bands=bands, band_order=["low", "mid", "high"])


@pytest.fixture
def two_band_sieve() -> Sieve:
    """A minimal 2-band sieve: {a, b} → lo, {c, d} → hi."""
    return Sieve(
        bands=pd.Series({"a": "lo", "b": "lo", "c": "hi", "d": "hi"}),
        band_order=["lo", "hi"],
    )


@pytest.fixture
def long_df() -> pd.DataFrame:
    """Long-form DataFrame for pivot tests."""
    return pd.DataFrame({
        "group":    ["a", "a", "b", "b", "a"],
        "category": ["X", "Y", "X", "Y", "X"],
        "value":    ["v1", "v2", "v3", "v4", "v5"],
    })
