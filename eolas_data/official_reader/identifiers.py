"""Deterministic Postgres identifiers (NAMEDATALEN-1 = 63 bytes)."""

from __future__ import annotations

import hashlib

RESERVED_RELATIONS = frozenset(
    {
        "eolas_official_reader_manifest",
        "eolas_official_reader_attributions",
    }
)
_MAX_BYTES = 63
_PREFIX_BYTES = 54


def physical_identifier(name: str, full_id: str) -> str:
    """Return the physical Postgres name for ``name``.

    If ``name`` is 63 bytes or fewer, it is used unchanged. Otherwise the
    first 54 bytes of ``name``, then ``_``, then the first 8 hex characters
    of sha1(full_id). ``full_id`` is ``namespace.table`` for tables and
    ``namespace.table.column`` for columns. The prefix never splits a
    UTF-8 character.
    """
    raw = name.encode("utf-8")
    if len(raw) <= _MAX_BYTES:
        return name
    prefix = raw[:_PREFIX_BYTES]
    while prefix and (prefix[-1] & 0xC0) == 0x80:
        prefix = prefix[:-1]
    digest = hashlib.sha1(full_id.encode("utf-8")).hexdigest()[:8]
    return prefix.decode("utf-8") + "_" + digest


def table_physical_name(namespace: str, table: str) -> str:
    return physical_identifier(table, f"{namespace}.{table}")


def column_physical_name(namespace: str, table: str, column: str) -> str:
    return physical_identifier(column, f"{namespace}.{table}.{column}")


def assert_not_reserved(physical: str) -> None:
    if physical in RESERVED_RELATIONS:
        raise ValueError(
            f"physical name {physical!r} collides with a reserved official-reader relation"
        )
