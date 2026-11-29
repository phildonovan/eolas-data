"""Store interface behind get() / get_local(). Default remains the file library."""

from __future__ import annotations

from typing import Any, Protocol

from eolas_data.official_reader.config import resolve_store
from eolas_data.official_reader.exceptions import OfficialReaderError, StoreConfigError


class OfficialStore(Protocol):
    def read(
        self,
        namespace: str,
        table: str,
        *,
        start: str | None = None,
        end: str | None = None,
        limit: int | None = None,
        org_id: str | None = None,
    ) -> Any: ...

    def manifest(self, namespace: str, table: str) -> dict | None: ...


def open_store(*, store: str | None = None, uri: str | None = None, schema: str | None = None):
    from eolas_data.official_reader.config import resolve_schema

    kind, conn = resolve_store(store=store, uri=uri)
    if kind in {"file", "library", ""}:
        return None  # caller keeps using the file library
    if kind != "postgres":
        raise StoreConfigError(f"unknown EOLAS_STORE {kind!r}")
    from eolas_data.official_reader.postgres import PostgresStore

    return PostgresStore(conn, schema=resolve_schema(schema=schema))
