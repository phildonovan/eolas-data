"""Live official-reader tests against a throwaway local Postgres.

Set EOLAS_TEST_PG_URL to a disposable database (never prod or a customer DB).
Tests are skipped when the URI is unset so the default suite stays green
in environments without a local server.
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from eolas_data.official_reader.exceptions import (
    CopyExactError,
    EntitlementError,
    LoadError,
    OfficialReaderError,
)
from eolas_data.official_reader.feeds import (
    FeedManifest,
    FeedPage,
    FeedSession,
)
from eolas_data.official_reader.identifiers import table_physical_name
from eolas_data.official_reader.nd_hash import hash_arrow_table, hash_parquet_file
from eolas_data.official_reader.postgres import (
    ATTRIBUTIONS_TABLE,
    MANIFEST_TABLE,
    PostgresFeedWriter,
    PostgresStore,
)
from eolas_data.official_reader.loader import load_snapshot

URI = os.environ.get("EOLAS_TEST_PG_URL")

pytestmark = pytest.mark.skipif(
    not URI,
    reason="EOLAS_TEST_PG_URL is not set (throwaway local Postgres only)",
)

ALLOW_CPI = {
    "namespace": "stats_nz",
    "table": "nz_cpi",
    "licence": "CC-BY 4.0",
    "attribution": "Stats NZ",
    "allowlist_version": "2026-11-29",
}
ALLOW_ND = {
    "namespace": "acc",
    "table": "acc_acl_injuries",
    "licence": "CC BY-ND 3.0 NZ",
    "attribution": "ACC",
    "allowlist_version": "2026-11-29",
}
ALLOW_FEED = {
    "namespace": "linz",
    "table": "nz_addresses_changes",
    "licence": "CC-BY 4.0",
    "attribution": "Toitū Te Whenua Land Information New Zealand (LINZ)",
    "allowlist_version": "2026-11-29",
}
ALLOW_LONG = {
    "namespace": "acc",
    "table": "acc_climbing_related_claims_lodged_between_1_january_2018_and_31_december_2022",
    "licence": "CC-BY 4.0",
    "attribution": "ACC",
    "allowlist_version": "2026-11-29",
}


def _write_parquet(path: Path, table: pa.Table) -> Path:
    pq.write_table(table, path)
    return path


def _cpi_table():
    return pa.table(
        {
            "date": pa.array(
                [date(2019, 1, 1), date(2020, 1, 1), date(2021, 1, 1), date(2022, 1, 1)],
                type=pa.date32(),
            ),
            "period": ["2019Q1", "2020Q1", "2021Q1", "2022Q1"],
            "value": pa.array([100.0, 102.5, 105.0, 108.25], type=pa.float64()),
        }
    )


@pytest.fixture
def store():
    schema = "or_" + uuid.uuid4().hex[:12]
    st = PostgresStore(URI, schema=schema)
    with st.connect() as conn:
        conn.execute(f'CREATE SCHEMA "{schema}"')
        st.ensure_catalog(conn)
        conn.commit()
    yield st
    with st.connect() as conn:
        conn.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        conn.commit()


def test_snapshot_copy_and_catalog_and_read_pushdown(store, tmp_path):
    path = _write_parquet(tmp_path / "nz_cpi.parquet", _cpi_table())
    load_snapshot(
        store,
        namespace="stats_nz",
        table="nz_cpi",
        parquet_path=path,
        allowlist_row=ALLOW_CPI,
        org_id="org-1",
        snapshot_id="snap-42",
        source_url="https://example.test/nz_cpi",
        last_refreshed_at="2026-01-15",
    )
    man = store.manifest(None, "nz_cpi")
    assert man["dataset_id"] == "nz_cpi"
    assert man["namespace"] == "stats_nz"
    assert man["table_name"] == "nz_cpi"
    assert man["physical_name"] == "nz_cpi"
    assert man["org_id"] == "org-1"
    assert man["snapshot_id"] == "snap-42"
    assert man["licence"] == "CC-BY 4.0"
    assert man["attribution"] == "Stats NZ"
    assert man["schema_version"] == 3

    cred = store.attributions(None, "nz_cpi")
    assert cred["licence"] == "CC-BY 4.0"
    assert "https://creativecommons.org/licenses/by/4.0/" in cred["notice"]
    assert "Stats NZ" in cred["notice"]
    assert "snap-42" in cred["notice"]

    all_rows = store.read(None, "nz_cpi")
    assert len(all_rows) == 4
    assert list(all_rows["period"]) == ["2019Q1", "2020Q1", "2021Q1", "2022Q1"]

    bounded = store.read(None, "nz_cpi", start="2020-01-01", end="2021-12-31")
    assert list(bounded["period"]) == ["2020Q1", "2021Q1"]

    latest = store.read(None, "nz_cpi", limit=2)
    assert list(latest["period"]) == ["2021Q1", "2022Q1"]

    both = store.read(None, "nz_cpi", start="2019-01-01", end="2022-12-31", limit=1)
    assert list(both["period"]) == ["2019Q1"]


def test_snapshot_replace_and_failed_replace_keeps_previous(store, tmp_path, monkeypatch):
    v1 = pa.table({"date": pa.array([date(2019, 1, 1)], type=pa.date32()), "value": [1.0]})
    v2 = pa.table({"date": pa.array([date(2020, 1, 1)], type=pa.date32()), "value": [2.0]})
    p1 = _write_parquet(tmp_path / "v1.parquet", v1)
    p2 = _write_parquet(tmp_path / "v2.parquet", v2)
    load_snapshot(store, namespace="stats_nz", table="nz_cpi", parquet_path=p1,
                  allowlist_row=ALLOW_CPI, org_id="org-1", snapshot_id="v1")
    load_snapshot(store, namespace="stats_nz", table="nz_cpi", parquet_path=p2,
                  allowlist_row=ALLOW_CPI, org_id="org-1", snapshot_id="v2")
    got = store.read(None, "nz_cpi")
    assert list(got["value"]) == [2.0]
    assert store.manifest(None, "nz_cpi")["snapshot_id"] == "v2"

    def boom(*args, **kwargs):
        raise RuntimeError("injected copy failure")

    monkeypatch.setattr(
        "eolas_data.official_reader.postgres.copy_rows", boom
    )
    with pytest.raises(RuntimeError, match="injected"):
        load_snapshot(store, namespace="stats_nz", table="nz_cpi", parquet_path=p1,
                      allowlist_row=ALLOW_CPI, org_id="org-1", snapshot_id="v3")
    got = store.read(None, "nz_cpi")
    assert list(got["value"]) == [2.0]
    assert store.manifest(None, "nz_cpi")["snapshot_id"] == "v2"


def test_no_10k_or_50k_cap_on_postgres_read(store, tmp_path):
    n = 12_000
    table = pa.table(
        {
            "date": pa.array([date(2020, 1, 1)] * n, type=pa.date32()),
            "value": list(range(n)),
        }
    )
    path = _write_parquet(tmp_path / "wide.parquet", table)
    load_snapshot(store, namespace="stats_nz", table="nz_cpi", parquet_path=path,
                  allowlist_row=ALLOW_CPI, org_id="org-1", snapshot_id="wide")
    got = store.read(None, "nz_cpi")
    assert len(got) == n
    capped = store.read(None, "nz_cpi", limit=3)
    assert len(capped) == 3


def test_get_resolves_mapped_physical_name_via_manifest(store, tmp_path):
    table = pa.table({"id": [1, 2], "n": [10, 20]})
    path = _write_parquet(tmp_path / "long.parquet", table)
    load_snapshot(
        store,
        namespace=ALLOW_LONG["namespace"],
        table=ALLOW_LONG["table"],
        parquet_path=path,
        allowlist_row=ALLOW_LONG,
        org_id="org-1",
        snapshot_id="s1",
    )
    expected_physical = table_physical_name(ALLOW_LONG["namespace"], ALLOW_LONG["table"])
    assert expected_physical == "acc_climbing_related_claims_lodged_between_1_january_2_ab951271"
    man = store.manifest(None, ALLOW_LONG["table"])
    assert man["physical_name"] == expected_physical
    assert man["physical_name"] != ALLOW_LONG["table"]
    got = store.read(None, ALLOW_LONG["table"])
    assert list(got["n"]) == [10, 20]


def test_refuse_non_allowlisted_and_missing_credit(store, tmp_path):
    path = _write_parquet(tmp_path / "x.parquet", _cpi_table())
    with pytest.raises(LoadError, match="not on the official-reader allowlist"):
        load_snapshot(
            store,
            namespace="oecd",
            table="nz_gdp",
            parquet_path=path,
            allowlist_row=None,
            org_id="org-1",
            snapshot_id="x",
        )
    with pytest.raises(LoadError, match="no credit"):
        load_snapshot(
            store,
            namespace="stats_nz",
            table="nz_cpi",
            parquet_path=path,
            allowlist_row={"namespace": "stats_nz", "table": "nz_cpi", "licence": "", "attribution": ""},
            org_id="org-1",
            snapshot_id="x",
        )
    with pytest.raises(OfficialReaderError, match="not in the official catalog|not on the"):
        store.read(None, "nz_cpi", allowlist={"other_table"})


def test_nd_copy_exact_hash_and_credits_not_on_rows(store, tmp_path):
    table = pa.table(
        {
            "injury": pa.array(["ACL", "ACL", "MCL"], type=pa.string()),
            "count": pa.array([1, 2, 3], type=pa.int64()),
            "rate": pa.array([0.0, float("nan"), -0.0], type=pa.float64()),
        }
    )
    path = _write_parquet(tmp_path / "nd.parquet", table)
    expected = hash_parquet_file(path)
    load_snapshot(
        store,
        namespace="acc",
        table="acc_acl_injuries",
        parquet_path=path,
        allowlist_row=ALLOW_ND,
        org_id="org-1",
        snapshot_id="nd1",
    )
    cols = store.column_names("acc", "acc_acl_injuries")
    assert cols == ["injury", "count", "rate"]
    assert "licence" not in cols and "org_id" not in cols and "snapshot_id" not in cols
    got = store.read_arrow("acc", "acc_acl_injuries")
    assert hash_arrow_table(got) == expected
    cred = store.attributions(None, "acc_acl_injuries")
    assert cred["licence"] == "CC BY-ND 3.0 NZ"
    assert "No changes (copied exactly)." in cred["notice"]
    assert "Redistribution permitted" not in cred["notice"]


def test_nd_rejects_nanosecond_timestamps(store, tmp_path):
    table = pa.table(
        {"ts": pa.array([0, 1], type=pa.timestamp("ns")), "v": [1, 2]}
    )
    path = _write_parquet(tmp_path / "ns.parquet", table)
    with pytest.raises(CopyExactError, match="nanosecond"):
        load_snapshot(
            store,
            namespace="acc",
            table="acc_acl_injuries",
            parquet_path=path,
            allowlist_row=ALLOW_ND,
            org_id="org-1",
            snapshot_id="nd-bad",
        )
    assert store.manifest(None, "acc_acl_injuries") is None


def test_drop_only_own_manifest_tables_when_allowlist_shrinks(store, tmp_path):
    path = _write_parquet(tmp_path / "cpi.parquet", _cpi_table())
    load_snapshot(store, namespace="stats_nz", table="nz_cpi", parquet_path=path,
                  allowlist_row=ALLOW_CPI, org_id="org-1", snapshot_id="s")
    # A table the customer created themselves, not in the manifest.
    with store.connect() as conn:
        conn.execute(f'CREATE TABLE "{store.schema}"."customer_own" (id int)')
        conn.commit()
    dropped = store.drop_unlisted({"some_other_table"}, org_id="org-1")
    assert "nz_cpi" in dropped
    assert store.manifest(None, "nz_cpi") is None
    with store.connect() as conn:
        row = conn.execute(
            "SELECT 1 FROM information_schema.tables "
            "WHERE table_schema = %s AND table_name = 'customer_own'",
            (store.schema,),
        ).fetchone()
        assert row is not None
        gone = conn.execute(
            "SELECT 1 FROM information_schema.tables "
            "WHERE table_schema = %s AND table_name = 'nz_cpi'",
            (store.schema,),
        ).fetchone()
        assert gone is None


def _feed_rows(start, end, *, floor=1, snap="s1"):
    return [
        {
            "_eolas_seq": i,
            "_eolas_op": "I",
            "_eolas_committed_at": f"2026-01-0{min(i, 9)}T00:00:00Z",
            "_eolas_snapshot_id": snap,
            "address_id": i * 10,
        }
        for i in range(start, end + 1)
    ]


class ScriptedTransport:
    def __init__(self, pages):
        self.pages = list(pages)
        self.calls = []

    def get_changes(self, base, *, since_seq, limit):
        self.calls.append((base, since_seq, limit))
        if not self.pages:
            raise AssertionError(f"unexpected call {base} {since_seq} {limit}")
        page = self.pages.pop(0)
        page.since_seq = since_seq
        return page


def test_feed_state_machine_against_real_postgres(store):
    ds = "linz.nz_addresses_changes"
    writer = PostgresFeedWriter(
        store,
        namespace="linz",
        table="nz_addresses_changes",
        org_id="org-1",
        allowlist_row=ALLOW_FEED,
    )
    # Multi-page first load, page size still requested at 50000.
    t = ScriptedTransport(
        [
            FeedPage(
                rows=_feed_rows(1, 2, floor=1),
                status=200,
                seq_high=2,
                seq_floor=1,
                row_count=2,
                truncated=True,
            ),
            FeedPage(
                rows=_feed_rows(3, 3, floor=1),
                status=200,
                seq_high=3,
                seq_floor=1,
                row_count=1,
                truncated=False,
            ),
        ]
    )
    session = FeedSession(t, allowlisted=lambda x: x == ds, is_entitled=lambda: True)
    man = session.first_load(ds, writer)
    assert man.seq_floor == 1 and man.seq_high == 3
    assert man.anchor_seq == 3
    assert t.calls[0][2] == 50_000
    live = store.read(None, "nz_addresses_changes")
    assert list(live["_eolas_seq"]) == [1, 2, 3]
    assert "_eolas_op" in live.columns
    cred = store.attributions(None, "nz_addresses_changes")
    assert cred["licence"] == "CC-BY 4.0"
    assert "_eolas_seq" in cred["notice"]

    # Refresh append + idempotent re-sent page.
    t2 = ScriptedTransport(
        [
            FeedPage(  # anchor check at W-1=2, limit=1
                rows=_feed_rows(3, 3, floor=1),
                status=200,
                seq_high=3,
                seq_floor=1,
                row_count=1,
                truncated=False,
            ),
            FeedPage(
                rows=_feed_rows(4, 5, floor=1),
                status=200,
                seq_high=5,
                seq_floor=1,
                row_count=2,
                truncated=False,
            ),
        ]
    )
    man2 = FeedSession(t2, allowlisted=lambda x: True, is_entitled=lambda: True).refresh(ds, man, writer)
    assert man2.seq_high == 5
    assert list(store.read(None, "nz_addresses_changes")["_eolas_seq"]) == [1, 2, 3, 4, 5]

    # Re-send page 4-5: ON CONFLICT DO NOTHING, no duplicate, no error.
    t3 = ScriptedTransport(
        [
            FeedPage(
                rows=_feed_rows(5, 5, floor=1),
                status=200,
                seq_high=5,
                seq_floor=1,
                row_count=1,
                truncated=False,
            ),
            FeedPage(
                rows=_feed_rows(4, 5, floor=1),
                status=200,
                seq_high=5,
                seq_floor=1,
                row_count=2,
                truncated=False,
            ),
        ]
    )
    man3 = FeedSession(t3, allowlisted=lambda x: True, is_entitled=lambda: True).refresh(ds, man2, writer)
    assert man3.seq_high == 5
    assert list(store.read(None, "nz_addresses_changes")["_eolas_seq"]) == [1, 2, 3, 4, 5]

    # Row-count shortfall rolls back and keeps the previous copy.
    t4 = ScriptedTransport(
        [
            FeedPage(
                rows=_feed_rows(5, 5, floor=1),
                status=200,
                seq_high=5,
                seq_floor=1,
                row_count=1,
                truncated=False,
            ),
            FeedPage(
                rows=_feed_rows(6, 6, floor=1),
                status=200,
                seq_high=6,
                seq_floor=1,
                row_count=99,  # shortfall
                truncated=False,
            ),
        ]
    )
    with pytest.raises(LoadError, match="Row-Count"):
        FeedSession(t4, allowlisted=lambda x: True, is_entitled=lambda: True).refresh(ds, man3, writer)
    assert list(store.read(None, "nz_addresses_changes")["_eolas_seq"]) == [1, 2, 3, 4, 5]
    assert store.manifest(None, "nz_addresses_changes")["seq_high"] == 5

    # 410 forces a full reload that replaces the table and records the new floor.
    t5 = ScriptedTransport(
        [
            FeedPage(rows=[], status=410, seq_high=None, seq_floor=40, row_count=0, truncated=False),
            FeedPage(
                rows=_feed_rows(40, 41, floor=40, snap="s2"),
                status=200,
                seq_high=41,
                seq_floor=40,
                row_count=2,
                truncated=False,
            ),
        ]
    )
    man5 = FeedSession(t5, allowlisted=lambda x: True, is_entitled=lambda: True).refresh(ds, man3, writer)
    assert man5.seq_floor == 40 and man5.seq_high == 41
    assert list(store.read(None, "nz_addresses_changes")["_eolas_seq"]) == [40, 41]


def test_advisory_lock_serialises_concurrent_feed_loads(store):
    ds = "linz.nz_addresses_changes"

    def writer():
        return PostgresFeedWriter(
            store,
            namespace="linz",
            table="nz_addresses_changes",
            org_id="org-1",
            allowlist_row=ALLOW_FEED,
        )

    t_first = ScriptedTransport(
        [
            FeedPage(
                rows=_feed_rows(1, 2, floor=1),
                status=200,
                seq_high=2,
                seq_floor=1,
                row_count=2,
                truncated=False,
            ),
        ]
    )
    t_second = ScriptedTransport(
        [
            FeedPage(
                rows=_feed_rows(1, 3, floor=1),
                status=200,
                seq_high=3,
                seq_floor=1,
                row_count=3,
                truncated=False,
            ),
        ]
    )
    started = threading.Event()
    held = threading.Event()
    results = {}

    class HoldingWriter:
        def __init__(self, inner):
            self.inner = inner

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def begin_staging(self):
            self.inner.begin_staging()
            started.set()
            held.wait(timeout=5)

        def swap_staging(self, manifest):
            return self.inner.swap_staging(manifest)

        def rollback(self):
            return self.inner.rollback()

        def insert_staging(self, rows):
            return self.inner.insert_staging(rows)

    def run_first():
        session = FeedSession(t_first, allowlisted=lambda x: True, is_entitled=lambda: True)
        results["first"] = session.first_load(ds, HoldingWriter(writer()))

    def run_second():
        started.wait(timeout=5)
        t0 = time.monotonic()
        session = FeedSession(t_second, allowlisted=lambda x: True, is_entitled=lambda: True)
        results["second"] = session.first_load(ds, writer())
        results["second_wait"] = time.monotonic() - t0

    a = threading.Thread(target=run_first)
    b = threading.Thread(target=run_second)
    a.start()
    started.wait(timeout=5)
    b.start()
    time.sleep(0.3)
    assert "second" not in results  # still waiting on the advisory lock
    held.set()
    a.join(timeout=5)
    b.join(timeout=5)
    assert a.is_alive() is False and b.is_alive() is False
    assert results["second_wait"] >= 0.25
    live = list(store.read(None, "nz_addresses_changes")["_eolas_seq"])
    # The second swap is the last commit; rows must match its watermark.
    man = store.manifest(None, "nz_addresses_changes")
    assert man["seq_high"] == max(live)
    assert set(live) <= {1, 2, 3}
    assert len(live) == man["seq_high"]


def test_client_get_reads_postgres_and_checks_entitlement(store, tmp_path, monkeypatch):
    from eolas_data import Client
    from eolas_data.official_reader.exceptions import EntitlementError

    path = _write_parquet(tmp_path / "nz_cpi.parquet", _cpi_table())
    load_snapshot(store, namespace="stats_nz", table="nz_cpi", parquet_path=path,
                  allowlist_row=ALLOW_CPI, org_id="org-1", snapshot_id="s")

    monkeypatch.setenv("EOLAS_STORE", "postgres")
    monkeypatch.setenv("EOLAS_POSTGRES_URI", URI)
    monkeypatch.setenv("EOLAS_OFFICIAL_SCHEMA", store.schema)

    def refuse(*args, **kwargs):
        raise EntitlementError("official reader is Enterprise only.")

    monkeypatch.setattr(
        "eolas_data.official_reader.entitlement.require_official_read",
        refuse,
    )
    with pytest.raises(EntitlementError, match="Enterprise only"):
        Client(api_key="vs_test").get("nz_cpi")

    def allow(*args, **kwargs):
        return {
            "org_id": "org-1",
            "plan": "enterprise",
            "subscription_status": "active",
            "allowlist": {"nz_cpi"},
        }

    monkeypatch.setattr(
        "eolas_data.official_reader.entitlement.require_official_read",
        allow,
    )
    df = Client(api_key="vs_ent").get("nz_cpi", start="2020-01-01", end="2021-12-31")
    assert list(df["period"]) == ["2020Q1", "2021Q1"]
