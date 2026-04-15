# weave

Producing polished Excel reports from pandas DataFrames involves more
than `.to_excel()`. In practice you run into recurring problems: rows
and columns that need a meaningful order before printing, cells that
must carry richer content than a single aggregated value, and tables
that are regenerated periodically and need a clear visual diff between
versions. Solving each of these ad-hoc, inline, leads to sprawling
build scripts that are hard to reason about or reuse.

**weave** packages transformations as first-class pandas accessors —
`.sieve`, `.rich_pivot`, and `.delta` — so they compose naturally with
the rest of a pandas workflow.

---

## rich_pivot — pivot with arbitrary cell logic

**Problem**: pivot long-form data where each cell is not a simple
aggregation but an arbitrary computation — e.g. rich text with
per-entry formatting for Excel output.

`pivot_rich` collects raw values per `(index, column)` bucket and
calls your `cell_func(list)` to produce each cell. The result is a
plain `pd.DataFrame`; openpyxl is never imported unless you explicitly
write to a sheet.

```python
def join_cell(values):
    return " / ".join(values)

df_pivot = df.rich_pivot.build(
    index=["region", "category"],
    columns="metric",
    values="entry",
    cell_func=join_cell,
    categories=["revenue", "cost", "margin"],  # fixed column order
)

# Write to an openpyxl worksheet (requires openpyxl extra)
ws = df_pivot.rich_pivot.write_sheet(
    ws,
    index_cols=["region", "category"],
    col_widths={"__index__": 20, "__body__": 15},
)
```

`cell_func` may return openpyxl `CellRichText` objects — `write_sheet`
passes them through directly.

---

## sieve — co-occurrence-aware index ordering

**Problem**: reorder the rows or columns of a DataFrame so that items
that co-occur in groups end up close together, while respecting hard
ordering constraints between named bands.

A **Sieve** partitions items into ordered bands; items within a band
are free to move. Constraints penalise items that co-occur being
placed far apart (`ProximityConstraint`) or appearing out of a
preferred order (`OrderConstraint`). The optimizer is
`scipy.optimize.differential_evolution`.

```python
import weave, pandas as pd

sieve = weave.Sieve(
    bands=pd.Series({"a": "group1", "b": "group1", "c": "group2"}),
    band_order=["group1", "group2"],
)
constraints = [weave.ProximityConstraint(groups=[["a", "b"]], penalty=None)]

new_index = df.index.sieve.reorder(sieve=sieve, constraints=constraints)
df2 = df.sieve.reorder_index(sieve=sieve, constraints=constraints)
df2 = df.sieve.reorder_columns(sieve=sieve, constraints=constraints)
```

Pass a `joblib.Memory` instance as `cache=` to memoize the
optimization across runs.

---

## delta — highlight what changed between two DataFrames

**Problem**: compare two consecutive versions of a DataFrame, detect
value changes (with per-column tolerance), added/removed rows and
columns, and produce a colour-coded `pd.Styler` ready for
`.to_excel()` or `.to_html()`.

```python
delta = new_df.delta.compare(old_df, tol=0.01)

# Inspect the diff programmatically
print(delta.added_rows)    # index labels new in new_df
print(delta.removed_cols)  # column labels dropped since old_df
print(delta.changed)       # bool DataFrame — True where values shifted

# Render with default highlight colours
styler = delta.style()
styler.to_excel(writer, sheet_name="comparison")

# Layer diff highlights on top of a custom base style
styler = delta.style(base=lambda df: df.style.apply(my_row_colors, axis=1))
```

`tol` can be a scalar or a `dict[column, float]` for per-column
control.
