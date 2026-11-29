"""Copy-exact ND hash: Parquet and Postgres go through the same Arrow IPC function."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc


def _canonical_float(values, typ):
    """Write -0.0 as +0.0. Preserve NaN (NaN == NaN for the sort key)."""
    # Handled at sort time; values themselves stay, except -0.0 -> +0.0.
    return values


def _normalise_column(array: pa.Array) -> pa.Array:
    typ = array.type
    if pa.types.is_floating(typ):
        # -0.0 -> +0.0. Keep NaN as NaN (not NULL).
        out = []
        for v in array.to_pylist():
            if v is None:
                out.append(None)
            elif isinstance(v, float) and math.isnan(v):
                out.append(v)
            elif v == 0.0:
                out.append(0.0)
            else:
                out.append(v)
        return pa.array(out, type=typ)
    return array


def _sort_key_item(value: Any):
    """NaN sorts after all non-NaN values; NaN == NaN for the sort key."""
    if value is None:
        return (2, 0)
    if isinstance(value, float) and math.isnan(value):
        return (1, 0)
    return (0, value)


def sort_table(table: pa.Table) -> pa.Table:
    rows = table.to_pylist()

    def key(row: dict) -> tuple:
        return tuple(_sort_key_item(row[name]) for name in table.column_names)

    rows_sorted = sorted(rows, key=key)
    arrays = []
    for name in table.column_names:
        col = pa.array([r[name] for r in rows_sorted], type=table.schema.field(name).type)
        arrays.append(_normalise_column(col))
    schema = pa.schema([pa.field(f.name, f.type) for f in table.schema])  # strip metadata
    return pa.Table.from_arrays(arrays, schema=schema)


def hash_arrow_table(table: pa.Table) -> str:
    """Canonical sha256 of an Arrow table as uncompressed IPC stream, no metadata."""
    canonical = sort_table(table)
    sink = pa.BufferOutputStream()
    writer = ipc.new_stream(sink, canonical.schema)
    writer.write_table(canonical)
    writer.close()
    return hashlib.sha256(sink.getvalue().to_pybytes()).hexdigest()


def hash_parquet_file(path) -> str:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    # Strip file and field metadata.
    schema = pa.schema([pa.field(f.name, f.type) for f in table.schema])
    table = table.cast(schema)
    return hash_arrow_table(table)
