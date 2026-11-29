"""Official-reader loader: allowlist credits, snapshot replace, ND copy-exact, feeds."""

from __future__ import annotations

import logging
from typing import Any, Callable

from eolas_data.official_reader.exceptions import CopyExactError, LoadError
from eolas_data.official_reader.identifiers import column_physical_name, table_physical_name, assert_not_reserved
from eolas_data.official_reader.notice import compose_notice, is_nd_licence

log = logging.getLogger("eolas.official_reader")

ALLOWLISTED_FEEDS = frozenset(
    {
        "linz.nz_property_titles_changes",
        "linz.nz_addresses_changes",
        "linz.nz_building_outlines_changes",
    }
)


def credits_from_allowlist(row: dict[str, str], *, glue_headers: dict | None = None) -> dict[str, str]:
    """Always use the allowlist value. Log a mismatch against Glue-derived headers."""
    licence = row["licence"]
    attribution = row["attribution"]
    headers = glue_headers or {}
    header_lic = headers.get("X-Eolas-Licence") or headers.get("licence")
    header_attr = headers.get("X-Eolas-Attribution") or headers.get("attribution")
    if header_lic and header_lic != licence:
        log.warning(
            "allowlist licence %r differs from Glue-derived %r for %s.%s; using the allowlist",
            licence, header_lic, row.get("namespace"), row.get("table"),
        )
    if header_attr and header_attr != attribution:
        log.warning(
            "allowlist attribution differs from Glue-derived header for %s.%s; using the allowlist",
            row.get("namespace"), row.get("table"),
        )
    return {"licence": licence, "attribution": attribution}


def check_nd_schema(namespace: str, table: str, column_names: list[str], types: list[str] | None = None) -> None:
    """Fail the load if an ND table has nanosecond timestamps or a column that needs mapping."""
    for name in column_names:
        physical = column_physical_name(namespace, table, name)
        if physical != name:
            raise CopyExactError(
                f"{namespace}.{table}: ND column {name!r} exceeds 63 bytes; "
                "copy-exact forbids renaming"
            )
    for typ in types or []:
        if typ in {"timestamp[ns]", "timestamp[ns, tz=UTC]"} or "timestamp[ns" in typ:
            raise CopyExactError(
                f"{namespace}.{table}: ND table has nanosecond timestamps; "
                "refusing to truncate to microseconds"
            )


def physical_or_fail_reserved(namespace: str, table: str) -> str:
    name = table_physical_name(namespace, table)
    assert_not_reserved(name)
    return name



def load_snapshot(
    store,
    *,
    namespace: str,
    table: str,
    parquet_path,
    allowlist_row: dict | None,
    org_id: str,
    snapshot_id: str | None = None,
    source_url: str | None = None,
    last_refreshed_at: str | None = None,
    current_state_filter: str | None = None,
) -> None:
    """Load an allowlisted snapshot into Postgres (snapshot replace, COPY)."""
    import pyarrow.parquet as pq

    if not allowlist_row:
        raise LoadError(f"{namespace}.{table} is not on the official-reader allowlist")
    licence = (allowlist_row.get("licence") or "").strip()
    attribution = (allowlist_row.get("attribution") or "").strip()
    if not licence and not attribution:
        raise LoadError(f"{namespace}.{table} has no credit row")

    physical = physical_or_fail_reserved(namespace, table)
    arrow = pq.read_table(parquet_path)
    names = list(arrow.column_names)
    types = [str(arrow.schema.field(n).type) for n in names]
    nd = is_nd_licence(licence)
    if nd:
        check_nd_schema(namespace, table, names, types)
        column_map = [(n, n) for n in names]
    else:
        column_map = [(n, column_physical_name(namespace, table, n)) for n in names]

    store.load_parquet(
        namespace=namespace,
        table=table,
        parquet_path=parquet_path,
        allowlist_row=allowlist_row,
        org_id=org_id,
        snapshot_id=snapshot_id,
        source_url=source_url,
        last_refreshed_at=last_refreshed_at,
        current_state_filter=current_state_filter,
        nd=nd,
        physical=physical,
        column_map=column_map,
    )
