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
