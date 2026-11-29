"""Optional Postgres store. Importing this module does not require psycopg;
opening a connection does (pip install eolas-data[postgres]).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Iterable

from eolas_data.official_reader.exceptions import LoadError, OfficialReaderError
from eolas_data.official_reader.identifiers import (
    assert_not_reserved,
    column_physical_name,
    table_physical_name,
)
from eolas_data.official_reader.notice import compose_notice

log = logging.getLogger("eolas.official_reader")

MANIFEST_TABLE = "eolas_official_reader_manifest"
ATTRIBUTIONS_TABLE = "eolas_official_reader_attributions"
SIDECAR_SCHEMA_VERSION = 3

DATE_FILTER_CANDIDATES = (
    "date",
    "time_frame",
    "open_date",
    "awarded_date",
    "start_date",
)


def _connect(uri: str):
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError as exc:
        raise OfficialReaderError(
            "The official Postgres reader needs the postgres extra. "
            "Install with: pip install 'eolas-data[postgres]'"
        ) from exc
    return psycopg.connect(uri, row_factory=dict_row)


def _sql():
    from psycopg import sql

    return sql


def qname(schema: str, name: str):
    sql = _sql()
    return sql.SQL("{}.{}").format(sql.Identifier(schema), sql.Identifier(name))


def pg_type_for_arrow(field) -> str:
    import pyarrow as pa

    t = field.type
    if pa.types.is_int8(t) or pa.types.is_int16(t) or pa.types.is_uint8(t) or pa.types.is_uint16(t):
        return "smallint"
    if pa.types.is_int32(t) or pa.types.is_uint32(t):
        return "integer"
    if pa.types.is_int64(t):
        return "bigint"
    if pa.types.is_uint64(t):
        return "numeric(20,0)"
    if pa.types.is_float32(t):
        return "real"
    if pa.types.is_float64(t):
        return "double precision"
    if pa.types.is_boolean(t):
        return "boolean"
    if pa.types.is_string(t) or pa.types.is_large_string(t):
        return "text"
    if pa.types.is_binary(t) or pa.types.is_large_binary(t):
        return "bytea"
    if pa.types.is_date(t):
        return "date"
    if pa.types.is_timestamp(t):
        return "timestamptz" if t.tz is not None else "timestamp"
    if pa.types.is_time(t):
        return "time"
    if pa.types.is_decimal(t):
        precision = t.precision or 38
        scale = t.scale or 0
        return f"numeric({precision},{scale})"
    return "text"


def copy_rows(conn, qualified, columns: list[str], rows: Iterable[tuple]) -> None:
    """COPY rows into qualified table. Monkeypatchable for failure tests."""
    sql = _sql()
    col_sql = sql.SQL(", ").join(sql.Identifier(c) for c in columns)
    stmt = sql.SQL("COPY {} ({}) FROM STDIN").format(qualified, col_sql)
    with conn.cursor() as cur:
        with cur.copy(stmt) as copy:
            for row in rows:
                copy.write_row(row)


def _arrow_row_tuples(table) -> list[tuple]:
    cols = [table.column(i).to_pylist() for i in range(table.num_columns)]
    return list(zip(*cols)) if cols else [()] * table.num_rows


def _staging_name(physical: str) -> str:
    import hashlib

    digest = hashlib.sha1(physical.encode("utf-8")).hexdigest()[:16]
    return f"eolas_stg_{digest}"


class PostgresStore:
    def __init__(self, uri: str, *, schema: str = "public"):
        self.uri = uri
        self.schema = schema

    def connect(self):
        return _connect(self.uri)

    def _conn(self):
        return self.connect()

    def ensure_catalog(self, conn) -> None:
        schema = qname(self.schema, MANIFEST_TABLE)
        attr = qname(self.schema, ATTRIBUTIONS_TABLE)
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {schema.as_string(conn)} (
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
            CREATE TABLE IF NOT EXISTS {attr.as_string(conn)} (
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
        key_str = f"{self.schema}.{namespace}.{table}"
        conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (key_str,))

    def _lookup_manifest(self, conn, namespace, table) -> dict | None:
        man = qname(self.schema, MANIFEST_TABLE)
        if namespace:
            row = conn.execute(
                f"SELECT * FROM {man.as_string(conn)} WHERE namespace = %s AND table_name = %s",
                (namespace, table),
            ).fetchone()
        else:
            row = conn.execute(
                f"SELECT * FROM {man.as_string(conn)} "
                "WHERE dataset_id = %s OR table_name = %s",
                (table, table),
            ).fetchone()
        return dict(row) if row else None

    def manifest(self, namespace, table) -> dict | None:
        with self.connect() as conn:
            return self._lookup_manifest(conn, namespace, table)

    def attributions(self, namespace, table) -> dict | None:
        man = self.manifest(namespace, table)
        if not man:
            return None
        attr = qname(self.schema, ATTRIBUTIONS_TABLE)
        with self.connect() as conn:
            row = conn.execute(
                f"SELECT * FROM {attr.as_string(conn)} WHERE dataset_id = %s",
                (man["dataset_id"],),
            ).fetchone()
        return dict(row) if row else None

    def column_names(self, namespace, table) -> list[str]:
        man = self.manifest(namespace, table)
        if not man:
            raise OfficialReaderError(f"{table} is not in the official catalog")
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = %s AND table_name = %s "
                "ORDER BY ordinal_position",
                (self.schema, man["physical_name"]),
            ).fetchall()
        return [r["column_name"] for r in rows]

    def _upsert_catalog(
        self,
        conn,
        *,
        dataset_id: str,
        namespace: str,
        table: str,
        physical: str,
        org_id: str,
        allowlist_row: dict,
        snapshot_id: str | None,
        seq_floor=None,
        seq_high=None,
        anchor_seq=None,
        anchor_committed_at=None,
        anchor_snapshot_id=None,
        source_url=None,
        last_refreshed_at=None,
        current_state_filter=None,
        loaded_at=None,
    ) -> str:
        loaded_at = loaded_at or datetime.now(timezone.utc)
        licence = allowlist_row["licence"]
        attribution = allowlist_row["attribution"]
        notice = compose_notice(
            namespace=namespace,
            table=table,
            licence=licence,
            attribution=attribution,
            source_url=source_url,
            last_refreshed_at=last_refreshed_at,
            snapshot_id=snapshot_id,
            seq_floor=seq_floor,
            seq_high=seq_high,
            current_state_filter=current_state_filter,
            loaded_at=loaded_at,
        )
        man = qname(self.schema, MANIFEST_TABLE)
        attr = qname(self.schema, ATTRIBUTIONS_TABLE)
        conn.execute(
            f"""
            INSERT INTO {man.as_string(conn)} (
                dataset_id, namespace, table_name, physical_name, org_id,
                allowlist_version, licence, attribution, snapshot_id,
                seq_floor, seq_high, anchor_seq, anchor_committed_at,
                anchor_snapshot_id, schema_version, loaded_at
            ) VALUES (
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s, %s
            )
            ON CONFLICT (dataset_id) DO UPDATE SET
                namespace = EXCLUDED.namespace,
                table_name = EXCLUDED.table_name,
                physical_name = EXCLUDED.physical_name,
                org_id = EXCLUDED.org_id,
                allowlist_version = EXCLUDED.allowlist_version,
                licence = EXCLUDED.licence,
                attribution = EXCLUDED.attribution,
                snapshot_id = EXCLUDED.snapshot_id,
                seq_floor = EXCLUDED.seq_floor,
                seq_high = EXCLUDED.seq_high,
                anchor_seq = EXCLUDED.anchor_seq,
                anchor_committed_at = EXCLUDED.anchor_committed_at,
                anchor_snapshot_id = EXCLUDED.anchor_snapshot_id,
                schema_version = EXCLUDED.schema_version,
                loaded_at = EXCLUDED.loaded_at
            """,
            (
                dataset_id,
                namespace,
                table,
                physical,
                org_id,
                allowlist_row.get("allowlist_version"),
                licence,
                attribution,
                snapshot_id,
                seq_floor,
                seq_high,
                anchor_seq,
                anchor_committed_at,
                anchor_snapshot_id,
                SIDECAR_SCHEMA_VERSION,
                loaded_at,
            ),
        )
        conn.execute(
            f"""
            INSERT INTO {attr.as_string(conn)} (
                dataset_id, namespace, table_name, org_id,
                licence, attribution, allowlist_version, notice,
                snapshot_id, loaded_at
            ) VALUES (
                %s, %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s
            )
            ON CONFLICT (dataset_id) DO UPDATE SET
                namespace = EXCLUDED.namespace,
                table_name = EXCLUDED.table_name,
                org_id = EXCLUDED.org_id,
                licence = EXCLUDED.licence,
                attribution = EXCLUDED.attribution,
                allowlist_version = EXCLUDED.allowlist_version,
                notice = EXCLUDED.notice,
                snapshot_id = EXCLUDED.snapshot_id,
                loaded_at = EXCLUDED.loaded_at
            """,
            (
                dataset_id,
                namespace,
                table,
                org_id,
                licence,
                attribution,
                allowlist_row.get("allowlist_version"),
                notice,
                snapshot_id,
                loaded_at,
            ),
        )
        return notice

    def load_parquet(
        self,
        *,
        namespace: str,
        table: str,
        parquet_path,
        allowlist_row: dict,
        org_id: str,
        snapshot_id: str | None,
        source_url=None,
        last_refreshed_at=None,
        current_state_filter=None,
        nd: bool = False,
        physical: str,
        column_map: list[tuple[str, str]],
    ) -> None:
        import pyarrow.parquet as pq

        arrow = pq.read_table(parquet_path)
        # Reorder / rename according to column_map: (source, physical)
        src_names = set(arrow.column_names)
        arrays = []
        fields = []
        physical_cols = []
        for src, phys in column_map:
            if src not in src_names:
                raise LoadError(f"{namespace}.{table}: column {src!r} missing from the parquet file")
            field = arrow.schema.field(src)
            arrays.append(arrow.column(src))
            fields.append(field)
            physical_cols.append(phys)
        import pyarrow as pa

        projected = pa.Table.from_arrays(arrays, names=physical_cols)
        stg = _staging_name(physical)
        live = qname(self.schema, physical)
        staging = qname(self.schema, stg)
        sql = _sql()
        col_defs = []
        for phys, field in zip(physical_cols, fields):
            src_field = arrow.schema.field(column_map[physical_cols.index(phys)][0])
            # use the original field for type
            orig = arrow.schema.field(next(s for s, p in column_map if p == phys))
            col_defs.append(
                sql.SQL("{} {}").format(sql.Identifier(phys), sql.SQL(pg_type_for_arrow(orig)))
            )
        create = sql.SQL("CREATE TABLE {} ({})").format(
            staging, sql.SQL(", ").join(col_defs)
        )
        with self.connect() as conn:
            self.ensure_catalog(conn)
            self.advisory_lock(conn, namespace, table)
            conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(staging))
            conn.execute(create)
            copy_rows(conn, staging, physical_cols, _arrow_row_tuples(projected))
            conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(live))
            conn.execute(
                sql.SQL("ALTER TABLE {} RENAME TO {}").format(staging, sql.Identifier(physical))
            )
            self._upsert_catalog(
                conn,
                dataset_id=table,
                namespace=namespace,
                table=table,
                physical=physical,
                org_id=org_id,
                allowlist_row=allowlist_row,
                snapshot_id=snapshot_id,
                source_url=source_url,
                last_refreshed_at=last_refreshed_at,
                current_state_filter=current_state_filter,
            )
            conn.commit()

    def _date_column(self, conn, physical: str) -> str | None:
        rows = conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = %s AND table_name = %s "
            "ORDER BY ordinal_position",
            (self.schema, physical),
        ).fetchall()
        names = [r["column_name"] for r in rows]
        return next((c for c in DATE_FILTER_CANDIDATES if c in names), None)

    def _select_sql(self, physical: str, date_col: str | None, start, end, limit, *, latest: bool):
        sql = _sql()
        parts = [sql.SQL("SELECT * FROM {}").format(qname(self.schema, physical))]
        wheres = []
        params: list[Any] = []
        if date_col and start is not None:
            wheres.append(sql.SQL("{} >= %s").format(sql.Identifier(date_col)))
            params.append(start)
        if date_col and end is not None:
            wheres.append(sql.SQL("{} <= %s").format(sql.Identifier(date_col)))
            params.append(end)
        if wheres:
            parts.append(sql.SQL(" WHERE ") + sql.SQL(" AND ").join(wheres))
        if date_col:
            direction = sql.SQL("DESC") if latest else sql.SQL("ASC")
            parts.append(
                sql.SQL(" ORDER BY {} {}").format(sql.Identifier(date_col), direction)
            )
        if limit is not None:
            parts.append(sql.SQL(" LIMIT %s"))
            params.append(int(limit))
        return sql.Composed(parts), params

    def read(
        self,
        namespace,
        table,
        *,
        start=None,
        end=None,
        limit=None,
        org_id=None,
        allowlist=None,
    ):
        import pandas as pd

        with self.connect() as conn:
            man = self._lookup_manifest(conn, namespace, table)
            if not man:
                raise OfficialReaderError(f"{table} is not in the official catalog")
            if allowlist is not None:
                keys = {
                    man["dataset_id"],
                    man["table_name"],
                    f"{man['namespace']}.{man['table_name']}",
                }
                if set(allowlist).isdisjoint(keys):
                    raise OfficialReaderError(
                        f"{man['dataset_id']} is not on the official-reader allowlist"
                    )
            date_col = self._date_column(conn, man["physical_name"])
            latest = date_col is not None and limit is not None and start is None and end is None
            stmt, params = self._select_sql(
                man["physical_name"], date_col, start if date_col else None, end if date_col else None, limit, latest=latest
            )
            rows = conn.execute(stmt, params).fetchall()
        df = pd.DataFrame(rows)
        if latest and date_col and not df.empty and date_col in df.columns:
            df = df.iloc[::-1].reset_index(drop=True)
        return df

    def read_arrow(self, namespace, table):
        import pyarrow as pa

        df = self.read(namespace, table)
        if df is None or df.empty:
            # still return a table with the right columns if possible
            names = self.column_names(namespace, table)
            return pa.table({n: pa.array([], type=pa.null()) for n in names})
        # Prefer explicit types for integers and strings so ND hashes stay stable.
        arrays = {}
        for col in df.columns:
            series = df[col]
            if str(series.dtype).startswith("int"):
                arrays[col] = pa.array(series.tolist(), type=pa.int64())
            elif str(series.dtype).startswith("float"):
                arrays[col] = pa.array(series.tolist(), type=pa.float64())
            elif series.dtype == object or str(series.dtype) == "string":
                arrays[col] = pa.array(series.tolist(), type=pa.string())
            else:
                arrays[col] = pa.array(series.tolist())
        return pa.table(arrays)

    def drop_unlisted(self, allowlisted_ids: set[str], *, org_id: str | None = None) -> list[str]:
        dropped: list[str] = []
        sql = _sql()
        with self.connect() as conn:
            self.ensure_catalog(conn)
            man = qname(self.schema, MANIFEST_TABLE)
            attr = qname(self.schema, ATTRIBUTIONS_TABLE)
            rows = conn.execute(f"SELECT * FROM {man.as_string(conn)}").fetchall()
            for row in rows:
                keys = {row["dataset_id"], row["table_name"], f"{row['namespace']}.{row['table_name']}"}
                if org_id is not None and row["org_id"] != org_id:
                    continue
                if keys & set(allowlisted_ids):
                    continue
                physical = row["physical_name"]
                if physical in {MANIFEST_TABLE, ATTRIBUTIONS_TABLE}:
                    continue
                conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(qname(self.schema, physical)))
                conn.execute(
                    f"DELETE FROM {attr.as_string(conn)} WHERE dataset_id = %s",
                    (row["dataset_id"],),
                )
                conn.execute(
                    f"DELETE FROM {man.as_string(conn)} WHERE dataset_id = %s",
                    (row["dataset_id"],),
                )
                log.info(
                    "official reader dropped %s.%s (%s) after allowlist shrink",
                    row["namespace"],
                    row["table_name"],
                    physical,
                )
                dropped.append(row["dataset_id"])
            conn.commit()
        return dropped


class PostgresFeedWriter:
    """Live feed writer: plain INSERT on staging, ON CONFLICT DO NOTHING on refresh."""

    def __init__(self, store: PostgresStore, *, namespace: str, table: str, org_id: str, allowlist_row: dict):
        self.store = store
        self.namespace = namespace
        self.table = table
        self.org_id = org_id
        self.allowlist_row = allowlist_row
        self.physical = table_physical_name(namespace, table)
        assert_not_reserved(self.physical)
        self._conn = None
        self._staging = None
        self._staging_created = False
        self._columns: list[str] = []

    def _enter(self):
        if self._conn is None:
            self._conn = self.store.connect()
            self.store.ensure_catalog(self._conn)
            self.store.advisory_lock(self._conn, self.namespace, self.table)
        return self._conn

    def _qual(self, name: str):
        return qname(self.store.schema, name)

    def begin_staging(self):
        conn = self._enter()
        sql = _sql()
        self._staging = _staging_name(self.physical)
        conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(self._qual(self._staging)))
        self._staging_created = False
        self._columns = []

    def _pg_type_for_value(self, name: str, value: Any) -> str:
        if name == "_eolas_seq":
            return "bigint"
        if isinstance(value, bool):
            return "boolean"
        if isinstance(value, int):
            return "bigint"
        if isinstance(value, float):
            return "double precision"
        return "text"

    def _create_table(self, name: str, columns: list[tuple[str, str]], *, unique_seq: bool) -> None:
        sql = _sql()
        defs = [sql.SQL("{} {}").format(sql.Identifier(c), sql.SQL(t)) for c, t in columns]
        if unique_seq and any(c == "_eolas_seq" for c, _ in columns):
            defs.append(sql.SQL("UNIQUE (_eolas_seq)"))
        self._conn.execute(
            sql.SQL("CREATE TABLE {} ({})").format(self._qual(name), sql.SQL(", ").join(defs))
        )

    def _ensure_staging(self, rows: list[dict]) -> None:
        if not rows:
            return
        sql = _sql()
        if not self._staging_created:
            cols = []
            seen = set()
            # Prefer a stable order: _eolas_* first, then others as they appear.
            keys = []
            for key in ("_eolas_seq", "_eolas_op", "_eolas_committed_at", "_eolas_snapshot_id"):
                if any(key in r for r in rows):
                    keys.append(key)
            for r in rows:
                for k in r:
                    if k not in keys:
                        keys.append(k)
            for k in keys:
                sample = next((r[k] for r in rows if r.get(k) is not None), None)
                cols.append((k, self._pg_type_for_value(k, sample)))
                seen.add(k)
            self._create_table(self._staging, cols, unique_seq=True)
            self._columns = [c for c, _ in cols]
            self._staging_created = True
        else:
            existing = set(self._columns)
            for r in rows:
                for k, v in r.items():
                    if k not in existing:
                        typ = self._pg_type_for_value(k, v)
                        self._conn.execute(
                            sql.SQL("ALTER TABLE {} ADD COLUMN {} {}").format(
                                self._qual(self._staging),
                                sql.Identifier(k),
                                sql.SQL(typ),
                            )
                        )
                        self._columns.append(k)
                        existing.add(k)

    def _plain_insert(self, table_name: str, rows: list[dict]) -> None:
        if not rows:
            return
        sql = _sql()
        cols = self._columns
        placeholders = sql.SQL(", ").join(sql.Placeholder() for _ in cols)
        col_sql = sql.SQL(", ").join(sql.Identifier(c) for c in cols)
        stmt = sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
            self._qual(table_name), col_sql, placeholders
        )
        tuples = [tuple(r.get(c) for c in cols) for r in rows]
        with self._conn.cursor() as cur:
            cur.executemany(stmt, tuples)

    def insert_staging(self, rows):
        if not rows:
            return
        self._ensure_staging(rows)
        self._plain_insert(self._staging, rows)

    def _write_catalog_from_manifest(self, manifest) -> None:
        self.store._upsert_catalog(
            self._conn,
            dataset_id=self.table,
            namespace=self.namespace,
            table=self.table,
            physical=self.physical,
            org_id=self.org_id,
            allowlist_row=self.allowlist_row,
            snapshot_id=None,
            seq_floor=getattr(manifest, "seq_floor", None),
            seq_high=getattr(manifest, "seq_high", None),
            anchor_seq=getattr(manifest, "anchor_seq", None),
            anchor_committed_at=getattr(manifest, "anchor_committed_at", None),
            anchor_snapshot_id=getattr(manifest, "anchor_snapshot_id", None),
        )

    def swap_staging(self, manifest):
        sql = _sql()
        conn = self._enter()
        if not self._staging_created:
            self._create_table(self._staging, [("_eolas_seq", "bigint")], unique_seq=True)
            self._columns = ["_eolas_seq"]
            self._staging_created = True
        conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(self._qual(self.physical)))
        conn.execute(
            sql.SQL("ALTER TABLE {} RENAME TO {}").format(
                self._qual(self._staging), sql.Identifier(self.physical)
            )
        )
        self._write_catalog_from_manifest(manifest)
        conn.commit()
        conn.close()
        self._conn = None
        self._staging = None

    def begin_refresh(self):
        conn = self._enter()
        # Load live column list for appends.
        rows = conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = %s AND table_name = %s "
            "ORDER BY ordinal_position",
            (self.store.schema, self.physical),
        ).fetchall()
        self._columns = [r["column_name"] for r in rows]

    def append_refresh(self, page):
        sql = _sql()
        rows = list(page.rows or [])
        expected = page.row_count if page.row_count is not None else len(rows)
        if not rows:
            if expected not in (0, None) and expected != 0:
                raise LoadError("Row-Count shortfall")
            if expected == 0 or expected is None:
                return
        # Add any new columns to the live table.
        existing = set(self._columns)
        for r in rows:
            for k, v in r.items():
                if k not in existing:
                    typ = self._pg_type_for_value(k, v)
                    self._conn.execute(
                        sql.SQL("ALTER TABLE {} ADD COLUMN {} {}").format(
                            self._qual(self.physical),
                            sql.Identifier(k),
                            sql.SQL(typ),
                        )
                    )
                    self._columns.append(k)
                    existing.add(k)
        cols = self._columns
        col_sql = sql.SQL(", ").join(sql.Identifier(c) for c in cols)
        placeholders = sql.SQL(", ").join(sql.Placeholder() for _ in cols)
        stmt = sql.SQL(
            "INSERT INTO {} ({}) VALUES ({}) ON CONFLICT (_eolas_seq) DO NOTHING RETURNING _eolas_seq"
        ).format(self._qual(self.physical), col_sql, placeholders)
        inserted_seqs = set()
        with self._conn.cursor() as cur:
            for r in rows:
                cur.execute(stmt, tuple(r.get(c) for c in cols))
                got = cur.fetchone()
                if got:
                    inserted_seqs.add(got["_eolas_seq"])
        already = 0
        for r in rows:
            seq = r.get("_eolas_seq")
            if seq in inserted_seqs:
                continue
            existing_row = self._conn.execute(
                sql.SQL("SELECT _eolas_committed_at, _eolas_snapshot_id FROM {} WHERE _eolas_seq = %s").format(
                    self._qual(self.physical)
                ),
                (seq,),
            ).fetchone()
            if existing_row is None:
                raise LoadError("Row-Count shortfall")
            if (
                existing_row["_eolas_committed_at"] != r.get("_eolas_committed_at")
                or existing_row["_eolas_snapshot_id"] != r.get("_eolas_snapshot_id")
            ):
                # NULL-safe: Python None == None already.
                if not (
                    existing_row["_eolas_committed_at"] == r.get("_eolas_committed_at")
                    and existing_row["_eolas_snapshot_id"] == r.get("_eolas_snapshot_id")
                ):
                    raise LoadError("conflicting _eolas_seq row")
            already += 1
        inserted = len(inserted_seqs)
        if inserted + already != expected:
            raise LoadError("Row-Count shortfall")

    def commit_refresh(self, manifest):
        conn = self._enter()
        self._write_catalog_from_manifest(manifest)
        conn.commit()
        conn.close()
        self._conn = None

    def rollback(self):
        if self._conn is not None:
            try:
                self._conn.rollback()
            finally:
                self._conn.close()
                self._conn = None
        self._staging = None
        self._staging_created = False
