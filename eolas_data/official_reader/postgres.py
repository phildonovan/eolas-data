"""Optional Postgres store. Importing this module does not require psycopg;
opening a connection does (pip install eolas-data[postgres]).
"""

from __future__ import annotations

from typing import Any

from eolas_data.official_reader.exceptions import OfficialReaderError
from eolas_data.official_reader.identifiers import (
    RESERVED_RELATIONS,
    assert_not_reserved,
    table_physical_name,
)

MANIFEST_TABLE = "eolas_official_reader_manifest"
ATTRIBUTIONS_TABLE = "eolas_official_reader_attributions"
SIDECAR_SCHEMA_VERSION = 3


def _connect(uri: str):
    try:
        import psycopg
    except ImportError as exc:
        raise OfficialReaderError(
            "The official Postgres reader needs the postgres extra. "
            "Install with: pip install 'eolas-data[postgres]'"
        ) from exc
    return psycopg.connect(uri)


class PostgresStore:
    def __init__(self, uri: str, *, schema: str = "public"):
        self.uri = uri
        self.schema = schema

    def _conn(self):
        return _connect(self.uri)

    def ensure_catalog(self, conn) -> None:
        q_schema = self.schema
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {q_schema}.{MANIFEST_TABLE} (
                dataset_id text PRIMARY KEY,
                namespace text NOT NULL,
                table_name text NOT NULL,
                physical_name text NOT NULL,
                org_id text NOT NULL,
                allowlist_version text,
                licence text,
                attribution text,
                snapshot_id text,
                seq_floor bigint,
                seq_high bigint,
                anchor_seq bigint,
                anchor_committed_at text,
                anchor_snapshot_id text,
                schema_version integer NOT NULL DEFAULT {SIDECAR_SCHEMA_VERSION},
                loaded_at timestamptz
            )
            """
        )
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {q_schema}.{ATTRIBUTIONS_TABLE} (
                dataset_id text PRIMARY KEY,
                namespace text NOT NULL,
                table_name text NOT NULL,
                org_id text NOT NULL,
                licence text,
                attribution text,
                allowlist_version text,
                notice text,
                snapshot_id text,
                loaded_at timestamptz
            )
            """
        )

    def advisory_lock(self, conn, namespace: str, table: str) -> None:
        # pg_advisory_xact_lock keyed on schema and table.
        key_str = f"{self.schema}.{namespace}.{table}"
        conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (key_str,))

    def read(self, namespace, table, *, start=None, end=None, limit=None, org_id=None):
        raise OfficialReaderError("PostgresStore.read is implemented against a live URI")

    def manifest(self, namespace: str, table: str) -> dict | None:
        return None
