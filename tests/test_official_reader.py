"""Official-reader unit tests (no live API, no customer DB, no AWS)."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pytest

from eolas_data.official_reader.config import resolve_store
from eolas_data.official_reader.entitlement import (
    EntitlementCache,
    build_entry,
    cache_is_valid,
    classify_transport,
    effective_now,
    entitlement_ok,
)
from eolas_data.official_reader.exceptions import (
    CopyExactError,
    EntitlementError,
    LoadError,
    StoreConfigError,
)
from eolas_data.official_reader.feeds import (
    FeedManifest,
    FeedPage,
    FeedPageError,
    FeedSession,
    PAGE_LIMIT,
    map_feed_path,
)
from eolas_data.official_reader.identifiers import (
    RESERVED_RELATIONS,
    physical_identifier,
    table_physical_name,
)
from eolas_data.official_reader.loader import check_nd_schema, credits_from_allowlist
from eolas_data.official_reader.nd_hash import hash_arrow_table
from eolas_data.official_reader.notice import compose_notice, is_nd_licence, licence_uri


# ----- identifiers -----

def test_physical_name_unchanged_when_short():
    assert table_physical_name("linz", "nz_cpi") == "nz_cpi"


def test_physical_name_matches_spec_example():
    table = "acc_climbing_related_claims_lodged_between_1_january_2018_and_31_december_2022"
    assert len(table.encode()) == 78
    assert (
        table_physical_name("acc", table)
        == "acc_climbing_related_claims_lodged_between_1_january_2_ab951271"
    )


def test_reserved_relation_names():
    assert "eolas_official_reader_manifest" in RESERVED_RELATIONS
    assert "eolas_official_reader_attributions" in RESERVED_RELATIONS


# ----- NOTICE -----

def test_notice_linz_feed_and_titles():
    text = compose_notice(
        namespace="linz",
        table="nz_building_outlines_changes",
        licence="CC-BY 4.0",
        attribution="Toitū Te Whenua Land Information New Zealand (LINZ)",
        source_url="https://data.linz.govt.nz/",
        last_refreshed_at="2026-11-01T00:00:00Z",
        seq_floor=1,
        seq_high=10,
        loaded_at=datetime(2026, 11, 29, 9, 0, tzinfo=timezone.utc),
    )
    assert "Contains data sourced from the LINZ Data Service" in text
    assert "https://creativecommons.org/licenses/by/4.0/" in text
    assert "_eolas_seq" in text
    text2 = compose_notice(
        namespace="linz",
        table="nz_property_titles",
        licence="CC-BY 4.0",
        attribution="Toitū Te Whenua Land Information New Zealand (LINZ)",
        current_state_filter="is_current = true",
        snapshot_id="abc",
        loaded_at=datetime(2026, 11, 29, 9, 0, tzinfo=timezone.utc),
    )
    assert "Contains data sourced from the LINZ Data Service" in text2
    assert "https://creativecommons.org/licenses/by/4.0/" in text2
    assert "eolas keeps version history (SCD2 columns)." in text2


def test_notice_nc_nd_rbnz_and_stats():
    nc = compose_notice(
        namespace="linz",
        table="nz_coastline_mean_high_water",
        licence="CC BY-NC 4.0",
        attribution="Toitū Te Whenua Land Information New Zealand (LINZ)",
        loaded_at=datetime(2026, 11, 29, 9, 0, tzinfo=timezone.utc),
    )
    assert "https://creativecommons.org/licenses/by-nc/4.0/" in nc
    assert "Redistribution permitted under the licence above" not in nc
    assert "Keep the credit and follow the stated terms." in nc
    nd = compose_notice(
        namespace="acc",
        table="acc_acl_injuries",
        licence="CC BY-ND 3.0 NZ",
        attribution="ACC",
        loaded_at=datetime(2026, 11, 29, 9, 0, tzinfo=timezone.utc),
    )
    assert "No changes (copied exactly)." in nd
    rbnz = compose_notice(
        namespace="rbnz",
        table="rbnz_m1_prices_longrun",
        licence="© Reserve Bank of New Zealand. Reproduced under the Reserve Bank's terms of use: the Reserve Bank of New Zealand is acknowledged as source and copyright owner, the material is reproduced accurately, and third-party material is excluded.",
        attribution="Reserve Bank of New Zealand (underlying series: Stats NZ)",
        source_url="https://www.rbnz.govt.nz/",
        last_refreshed_at="2026-10-01",
        loaded_at=datetime(2026, 11, 29, 9, 0, tzinfo=timezone.utc),
    )
    assert "creativecommons.org" not in rbnz
    stats = compose_notice(
        namespace="stats_nz",
        table="nz_cpi",
        licence="CC-BY 4.0",
        attribution="Stats NZ",
        source_url="https://www.stats.govt.nz/",
        last_refreshed_at="2026-11-01",
        loaded_at=datetime(2026, 11, 29, 9, 0, tzinfo=timezone.utc),
    )
    assert "Source URL: https://www.stats.govt.nz/" in stats
    assert "Data as of: 2026-11-01" in stats
    addresses = compose_notice(
        namespace="linz",
        table="nz_addresses",
        licence="CC-BY 4.0",
        attribution="Toitū Te Whenua Land Information New Zealand (LINZ)",
        current_state_filter="is_current = true",
        loaded_at=datetime(2026, 11, 29, 9, 0, tzinfo=timezone.utc),
    )
    assert "eolas keeps version history (SCD2 columns)." in addresses


def test_is_nd_does_not_match_rbnz_and():
    rbnz = "© Reserve Bank of New Zealand. Reproduced under the Reserve Bank's terms of use: the Reserve Bank of New Zealand is acknowledged as source and copyright owner, the material is reproduced accurately, and third-party material is excluded."
    assert is_nd_licence(rbnz) is False
    assert is_nd_licence("CC BY-ND 3.0 NZ") is True


# ----- credits -----

def test_credits_come_from_allowlist_and_log_mismatch(caplog):
    row = {
        "namespace": "acc",
        "table": "acc_acl_injuries",
        "licence": "CC BY-ND 3.0 NZ",
        "attribution": "ACC",
    }
    got = credits_from_allowlist(row, glue_headers={"X-Eolas-Licence": "CC-BY 4.0"})
    assert got["licence"] == "CC BY-ND 3.0 NZ"
    assert "allowlist licence" in caplog.text


def test_nd_schema_rejects_mapped_column_and_ns_timestamp():
    long_col = "x" * 70
    with pytest.raises(CopyExactError, match="exceeds 63 bytes"):
        check_nd_schema("acc", "acc_acl_injuries", [long_col])
    with pytest.raises(CopyExactError, match="nanosecond"):
        check_nd_schema("acc", "acc_acl_injuries", ["when"], types=["timestamp[ns]"])


# ----- store config -----

def test_postgres_store_without_uri_fails_clearly(monkeypatch):
    monkeypatch.setenv("EOLAS_STORE", "postgres")
    monkeypatch.delenv("EOLAS_POSTGRES_URI", raising=False)
    monkeypatch.delenv("EOLAS_DATABASE_URI", raising=False)
    with patch("eolas_data.official_reader.config._read_config", return_value={}):
        with pytest.raises(StoreConfigError, match="will not fall back"):
            resolve_store()


def test_default_store_is_file(monkeypatch):
    monkeypatch.delenv("EOLAS_STORE", raising=False)
    with patch("eolas_data.official_reader.config._read_config", return_value={}):
        kind, uri = resolve_store()
    assert kind == "file" and uri is None


# ----- entitlement cache -----

def _me(**over):
    now = datetime(2026, 11, 29, 8, 0, tzinfo=timezone.utc)
    body = {
        "plan": "enterprise",
        "org_id": "42",
        "subscription_status": "active",
        "past_due_since": None,
        "grace_ends_at": None,
        "checked_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cache_until": (now + timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    body.update(over)
    return body, now


def test_cache_valid_inside_window_and_expired_after():
    me, now = _me()
    with patch("eolas_data.official_reader.entitlement.boottime_now", return_value=None):
        entry = build_entry(me, allowlist={"version": "2026-11-29"}, http_date=now, previous_checked_at=None, wall_now=now)
        entry["boottime_at_check"] = None
        entry["boot_id"] = None
        assert cache_is_valid(entry, wall_now=now + timedelta(hours=3, minutes=59))
        # Valid iff effective_now < cache_until; the exact instant is expired.
        assert not cache_is_valid(entry, wall_now=now + timedelta(hours=4))


def test_clock_rollback_fails_closed_on_wall_clock():
    me, now = _me()
    with patch("eolas_data.official_reader.entitlement.boottime_now", return_value=None):
        entry = build_entry(me, allowlist=None, http_date=now, previous_checked_at=None, wall_now=now)
        entry["boottime_at_check"] = None
        entry["boot_id"] = None
        with pytest.raises(EntitlementError, match="before checked_at"):
            effective_now(entry, wall_now=now - timedelta(minutes=1))


def test_boot_id_change_fails_closed():
    me, now = _me()
    with patch("eolas_data.official_reader.entitlement.boottime_now", return_value=100.0), patch(
        "eolas_data.official_reader.entitlement.boot_id", return_value="boot-a"
    ):
        entry = build_entry(me, allowlist=None, http_date=now, previous_checked_at=None, wall_now=now)
    with patch("eolas_data.official_reader.entitlement.boottime_now", return_value=110.0), patch(
        "eolas_data.official_reader.entitlement.boot_id", return_value="boot-b"
    ):
        with pytest.raises(EntitlementError, match="boot id changed"):
            effective_now(entry, wall_now=now + timedelta(seconds=10))


def test_future_dated_checked_at_fails_closed():
    me, now = _me()
    me["checked_at"] = (now + timedelta(minutes=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
    me["cache_until"] = (now + timedelta(hours=4, minutes=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with pytest.raises(EntitlementError, match="5 minutes"):
        build_entry(me, allowlist=None, http_date=now, previous_checked_at=None, wall_now=now)


def test_200_fail_and_4xx_clear_cache_but_bulk_403_and_5xx_do_not(tmp_path):
    cache = EntitlementCache(tmp_path / "cache.json")
    me, now = _me()
    entry = build_entry(me, allowlist={"version": "2026-11-29", "datasets": []}, http_date=now, previous_checked_at=None, wall_now=now)
    cache.put("k", "42", entry)
    assert cache.get("k", "42")
    # /v1/me 200-fail / 401 / 403 / 402 clear
    assert classify_transport(401) == "clear"
    assert classify_transport(403) == "clear"
    assert classify_transport(402) == "clear"
    # licence-gate 403 on /v1/bulk is a per-table failure: caller must not clear
    # (this function is for /v1/me only; the loader keeps the cache).
    assert classify_transport(503) == "unreachable"
    assert classify_transport(429) == "unreachable"
    assert classify_transport(None, timeout=True) == "unreachable"


def test_inactive_or_missing_org_is_not_entitled():
    me, now = _me(subscription_status="inactive")
    with pytest.raises(EntitlementError, match="inactive"):
        build_entry(me, allowlist=None, http_date=now, previous_checked_at=None, wall_now=now)
    me, now = _me(org_id=None)
    with pytest.raises(EntitlementError, match="organisation-bound"):
        build_entry(me, allowlist=None, http_date=now, previous_checked_at=None, wall_now=now)


# ----- ND hash -----

def test_nd_hash_stable_and_nan_and_neg_zero():
    t1 = pa.table({"a": [1.0, 0.0, float("nan")], "b": ["x", "y", "z"]})
    t2 = pa.table({"a": [float("nan"), -0.0, 1.0], "b": ["z", "y", "x"]})
    assert hash_arrow_table(t1) == hash_arrow_table(t2)
    t3 = pa.table({"a": [1.0, 0.0, None], "b": ["x", "y", "z"]})
    assert hash_arrow_table(t1) != hash_arrow_table(t3)


# ----- feeds -----

class FakeTransport:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def get_changes(self, base, *, since_seq, limit):
        self.calls.append((base, since_seq, limit))
        if not self.script:
            raise AssertionError(f"unexpected call {base} {since_seq} {limit}")
        page = self.script.pop(0)
        page.since_seq = since_seq
        return page


class MemoryWriter:
    def __init__(self):
        self.live = []
        self.staging = None
        self.manifest = None
        self.rolled_back = False
        self.refresh_rows = []
        self.committed = False
        self.fail_duplicate = False
        self.row_count_mismatch = False

    def begin_staging(self):
        self.staging = []

    def insert_staging(self, rows):
        seqs = {r["_eolas_seq"] for r in self.staging}
        for r in rows:
            if r["_eolas_seq"] in seqs:
                raise LoadError("duplicate _eolas_seq in staging")
            seqs.add(r["_eolas_seq"])
            self.staging.append(r)

    def swap_staging(self, manifest):
        self.live = list(self.staging)
        self.manifest = manifest
        self.staging = None
        self.committed = True

    def begin_refresh(self):
        self.refresh_rows = []
        self.rolled_back = False
        self.committed = False

    def append_refresh(self, page):
        if self.row_count_mismatch:
            raise LoadError("Row-Count shortfall")
        existing = {r["_eolas_seq"]: r for r in self.live + self.refresh_rows}
        inserted = 0
        already = 0
        for r in page.rows:
            prev = existing.get(r["_eolas_seq"])
            if prev is None:
                self.refresh_rows.append(r)
                existing[r["_eolas_seq"]] = r
                inserted += 1
            else:
                if prev.get("_eolas_committed_at") != r.get("_eolas_committed_at") or prev.get(
                    "_eolas_snapshot_id"
                ) != r.get("_eolas_snapshot_id"):
                    raise LoadError("conflicting _eolas_seq row")
                already += 1
        expected = page.row_count if page.row_count is not None else len(page.rows)
        if inserted + already != expected:
            raise LoadError("Row-Count shortfall")

    def commit_refresh(self, manifest):
        self.live.extend(self.refresh_rows)
        self.manifest = manifest
        self.committed = True

    def rollback(self):
        self.rolled_back = True
        self.staging = None
        self.refresh_rows = []
        self.committed = False


def _row(seq, committed="t1", snap="s1"):
    return {"_eolas_seq": seq, "_eolas_op": "I", "_eolas_committed_at": committed, "_eolas_snapshot_id": snap, "id": seq}


def _page(rows, *, high, floor=1, truncated=False, status=200, retry_after=None, row_count=None):
    return FeedPage(
        rows=rows,
        status=status,
        seq_high=high,
        seq_floor=floor,
        row_count=len(rows) if row_count is None else row_count,
        truncated=truncated,
        retry_after=retry_after,
    )


def _session(script, allow=True, entitled=True):
    return FeedSession(
        FakeTransport(script),
        allowlisted=lambda _id: allow,
        is_entitled=lambda: entitled,
    )


def test_multi_page_first_load_and_page_size():
    transport = FakeTransport(
        [
            _page([_row(1), _row(2)], high=2, truncated=True),
            _page([_row(3)], high=3, truncated=False),
        ]
    )
    sess = FeedSession(transport, allowlisted=lambda i: True, is_entitled=lambda: True)
    w = MemoryWriter()
    man = sess.first_load("linz.nz_addresses_changes", w)
    assert [r["_eolas_seq"] for r in w.live] == [1, 2, 3]
    assert man.seq_floor == 1 and man.seq_high == 3
    assert man.anchor_seq == 3
    assert all(c[2] == PAGE_LIMIT for c in transport.calls)
    assert all("_eolas_seq" in r and "_eolas_op" in r for r in w.live)


def test_refresh_append_and_idempotent_resent_page():
    stored = FeedManifest(seq_floor=1, seq_high=3, anchor_seq=3, anchor_committed_at="t1", anchor_snapshot_id="s1")
    w = MemoryWriter()
    w.live = [_row(1), _row(2), _row(3)]
    script = [
        _page([_row(3)], high=3, truncated=False),  # anchor
        _page([_row(4), _row(5)], high=5, truncated=False),
    ]
    man = _session(script).refresh("linz.nz_addresses_changes", stored, w)
    assert man.seq_high == 5
    assert [r["_eolas_seq"] for r in w.live] == [1, 2, 3, 4, 5]
    # Re-send page 4-5: conflict is identical, so no error and no duplicate.
    w2 = MemoryWriter()
    w2.live = list(w.live)
    script2 = [
        _page([_row(5)], high=5, truncated=False),
        _page([_row(4), _row(5)], high=5, truncated=False),
    ]
    _session(script2).refresh("linz.nz_addresses_changes", man, w2)
    assert [r["_eolas_seq"] for r in w2.live] == [1, 2, 3, 4, 5]


def test_410_forces_full_reload_new_floor():
    stored = FeedManifest(seq_floor=10, seq_high=20, anchor_seq=20, anchor_committed_at="t", anchor_snapshot_id="s")
    w = MemoryWriter()
    w.live = [_row(20)]
    script = [
        _page([], high=None, status=410, truncated=False, row_count=0),
        _page([_row(100), _row(101)], high=101, floor=100, truncated=False),
    ]
    man = _session(script).refresh("linz.nz_addresses_changes", stored, w)
    assert man.seq_floor == 100 and man.seq_high == 101
    assert [r["_eolas_seq"] for r in w.live] == [100, 101]


def test_recreated_feed_caught_by_anchor():
    stored = FeedManifest(seq_floor=1, seq_high=50, anchor_seq=50, anchor_committed_at="old", anchor_snapshot_id="old")
    w = MemoryWriter()
    w.live = [_row(50, "old", "old")]
    script = [
        _page([_row(50, "new", "new")], high=50, truncated=False),  # different anchor
        _page([_row(1), _row(2)], high=2, floor=1, truncated=False),  # full reload
    ]
    man = _session(script).refresh("linz.nz_addresses_changes", stored, w)
    assert [r["_eolas_seq"] for r in w.live] == [1, 2]
    assert man.seq_high == 2


def test_w_zero_skips_anchor_and_does_not_request_since_seq_minus_one():
    stored = FeedManifest(seq_floor=None, seq_high=0)
    w = MemoryWriter()
    transport = FakeTransport([_page([_row(1)], high=1, floor=1, truncated=False)])
    sess = FeedSession(transport, allowlisted=lambda i: True, is_entitled=lambda: True)
    sess.refresh("linz.nz_addresses_changes", stored, w)
    assert all(since >= 0 for _, since, _ in transport.calls)
    assert all(since != -1 for _, since, _ in transport.calls)


def test_w_one_anchor_at_since_seq_zero():
    stored = FeedManifest(seq_floor=1, seq_high=1, anchor_seq=1, anchor_committed_at="t1", anchor_snapshot_id="s1")
    # Different row at seq-high of retained floor: reload
    w = MemoryWriter()
    w.live = [_row(1)]
    script = [
        _page([_row(4, "other", "o")], high=4, floor=4, truncated=False),
        _page([_row(4, "other", "o"), _row(5, "other", "o")], high=5, floor=4, truncated=False),
    ]
    man = _session(script).refresh("linz.nz_addresses_changes", stored, w)
    assert man.seq_floor == 4
    # Matching seq-1 row passes
    w2 = MemoryWriter()
    w2.live = [_row(1)]
    script2 = [
        _page([_row(1)], high=1, truncated=False),
        _page([], high=1, truncated=False, row_count=0),  # no-op
    ]
    man2 = _session(script2).refresh("linz.nz_addresses_changes", stored, w2)
    assert man2.seq_high == 1 and man2.anchor_seq == 1
    assert w2.live == [_row(1)]  # unchanged


def test_null_snapshot_id_anchor_matches_and_no_loop():
    stored = FeedManifest(seq_floor=1, seq_high=2, anchor_seq=2, anchor_committed_at="t1", anchor_snapshot_id=None)
    w = MemoryWriter()
    w.live = [_row(1), _row(2, snap=None)]
    script = [
        _page([_row(2, snap=None)], high=2, truncated=False),
        _page([], high=2, truncated=False, row_count=0),
    ]
    man = _session(script).refresh("linz.nz_addresses_changes", stored, w)
    assert man.anchor_snapshot_id is None
    assert man.seq_high == 2


def test_noop_refresh_leaves_watermark():
    stored = FeedManifest(seq_floor=1, seq_high=9, anchor_seq=9, anchor_committed_at="t1", anchor_snapshot_id="s1")
    w = MemoryWriter()
    w.live = [_row(9)]
    script = [
        _page([_row(9)], high=9, truncated=False),
        _page([], high=9, truncated=False, row_count=0),
    ]
    man = _session(script).refresh("linz.nz_addresses_changes", stored, w)
    assert man is stored
    assert w.live == [_row(9)]
    assert w.committed is False


def test_floor_fell_and_head_fell_on_refresh_only():
    stored = FeedManifest(seq_floor=50, seq_high=80, anchor_seq=80, anchor_committed_at="t1", anchor_snapshot_id="s1")
    w = MemoryWriter()
    w.live = [_row(80)]
    script = [
        _page([_row(80)], high=80, floor=50, truncated=False),
        _page([_row(81)], high=81, floor=10, truncated=False),  # floor fell
        _page([_row(10), _row(11)], high=11, floor=10, truncated=False),
    ]
    man = _session(script).refresh("linz.nz_addresses_changes", stored, w)
    assert man.seq_floor == 10
    # Head fell on a refresh page
    w2 = MemoryWriter()
    w2.live = [_row(80)]
    script2 = [
        _page([_row(80)], high=80, floor=50, truncated=False),
        _page([], high=10, floor=10, truncated=False, row_count=0),  # Seq-High 10 < since 80
        _page([_row(10)], high=10, floor=10, truncated=False),
    ]
    man2 = _session(script2).refresh("linz.nz_addresses_changes", stored, w2)
    assert man2.seq_high == 10


def test_empty_truncated_true_continues_and_non_increasing_fails():
    w = MemoryWriter()
    script = [
        _page([_row(1)], high=5, truncated=True),
        _page([], high=10, truncated=True, row_count=0),  # gap, continue
        _page([_row(11)], high=11, truncated=False),
    ]
    man = _session(script).first_load("linz.nz_addresses_changes", w)
    assert man.seq_high == 11
    w2 = MemoryWriter()
    with pytest.raises(FeedPageError, match="did not strictly increase"):
        _session(
            [
                _page([_row(1)], high=5, truncated=True),
                _page([], high=5, truncated=True, row_count=0),
            ]
        ).first_load("linz.nz_addresses_changes", w2)
    assert w2.live == []  # previous (empty) copy kept; staging rolled back


def test_duplicate_staging_and_row_count_shortfall():
    w = MemoryWriter()
    with pytest.raises(LoadError, match="duplicate"):
        _session(
            [_page([_row(1), _row(1)], high=1, truncated=False)]
        ).first_load("linz.nz_addresses_changes", w)
    w2 = MemoryWriter()
    w2.live = [_row(1)]
    stored = FeedManifest(seq_floor=1, seq_high=1, anchor_seq=1, anchor_committed_at="t1", anchor_snapshot_id="s1")
    w2.row_count_mismatch = True
    with pytest.raises(LoadError, match="Row-Count"):
        _session(
            [
                _page([_row(1)], high=1, truncated=False),
                _page([_row(2)], high=2, truncated=False),
            ]
        ).refresh("linz.nz_addresses_changes", stored, w2)
    assert w2.rolled_back is True
    assert w2.live == [_row(1)]


def test_413_keeps_previous_copy_and_503_retries():
    stored = FeedManifest(seq_floor=1, seq_high=1, anchor_seq=1, anchor_committed_at="t1", anchor_snapshot_id="s1")
    w = MemoryWriter()
    w.live = [_row(1)]
    with pytest.raises(FeedPageError, match="413"):
        _session(
            [
                _page([_row(1)], high=1, truncated=False),
                _page([], high=None, status=413, truncated=False, row_count=0),
            ]
        ).refresh("linz.nz_addresses_changes", stored, w)
    assert w.live == [_row(1)]
    # 503 retried then fails after 5
    w2 = MemoryWriter()
    busy = [_page([], high=None, status=503, truncated=False, row_count=0, retry_after=1)] * 6
    with pytest.raises(FeedPageError, match="503"):
        _session(busy).first_load("linz.nz_addresses_changes", w2)


def test_non_licence_403_does_not_use_entitlement_path():
    # The feed session raises FeedPageError, and entitlement is a separate flag.
    # A 403 must not be treated as an entitlement decision here.
    w = MemoryWriter()
    entitled = {"ok": True}

    def is_entitled():
        return entitled["ok"]

    sess = FeedSession(
        FakeTransport([_page([], high=None, status=403, truncated=False, row_count=0)]),
        allowlisted=lambda i: True,
        is_entitled=is_entitled,
    )
    with pytest.raises(FeedPageError, match="403"):
        sess.first_load("linz.nz_addresses_changes", w)
    assert entitled["ok"] is True  # unchanged; caller must not clear the cache


def test_non_allowlisted_feed_refused_and_entitlement_applies_to_reads():
    with pytest.raises(LoadError, match="not on the official-reader allowlist"):
        _session([], allow=False).first_load("mbie.fuel_prices_weekly_changes", MemoryWriter())
    with pytest.raises(LoadError, match="not entitled"):
        _session([_page([_row(1)], high=1, truncated=False)], entitled=False).first_load(
            "linz.nz_addresses_changes", MemoryWriter()
        )


def test_map_feed_path():
    assert map_feed_path("linz.nz_property_titles_changes") == ("linz", "nz_property_titles")


def test_client_get_fails_clearly_when_postgres_store_has_no_uri(monkeypatch):
    from eolas_data import Client

    monkeypatch.setenv("EOLAS_STORE", "postgres")
    monkeypatch.delenv("EOLAS_POSTGRES_URI", raising=False)
    monkeypatch.delenv("EOLAS_DATABASE_URI", raising=False)
    with patch("eolas_data.official_reader.config._read_config", return_value={}):
        with pytest.raises(StoreConfigError, match="will not fall back"):
            Client(api_key="vs_test").get("nz_cpi")
