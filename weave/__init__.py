"""
weave — powerful pandas DataFrame transformations as first-class accessors.

Three sub-libraries, one import:

* :mod:`weave.sieve`       — proximity-based index/column reordering
* :mod:`weave.rich_pivot`  — pivot with user-defined cell assembly + Excel output
* :mod:`weave.delta`       — diff and highlight changes between two DataFrames

Importing ``weave`` registers all pandas accessors::

    import weave

    # sieve: reorder an index so that related items cluster together
    new_index = df.index.sieve.reorder(sieve=..., constraints=[...])

    # rich_pivot: pivot long-form data with arbitrary per-cell rendering
    df_out = df.rich_pivot.build(index=..., columns=..., values=..., cell_func=...)
    df_out.rich_pivot.write_sheet(ws, index_cols=[...])

    # delta: compare two DataFrames and produce a styled diff
    styler = new_df.delta.compare(old_df, tol=0.1).style()
    styler.to_excel(writer, "my_sheet")
"""

from .sieve import (
    Sieve,
    ProximityConstraint,
    OrderConstraint,
    default_proximity_penalty,
    build_cost_function,
    optimize_order,
)
from .rich_pivot import pivot_rich, write_sheet, write_rich_df
from .delta import FrameDelta

__all__ = [
    # sieve
    "Sieve",
    "ProximityConstraint",
    "OrderConstraint",
    "default_proximity_penalty",
    "build_cost_function",
    "optimize_order",
    # rich_pivot
    "pivot_rich",
    "write_sheet",
    "write_rich_df",
    # delta
    "FrameDelta",
]
