"""EO-23 (1.15.1): the API key never follows a redirect off the API origin.

``requests`` strips only ``Authorization`` on a cross-host redirect, so the
client's ``X-API-Key`` header needs its own guard. These tests drive real
``requests`` redirect handling through the ``responses`` adapter mock.
"""
from __future__ import annotations

import logging

import pytest
import responses as resp_lib
from responses import matchers

from eolas_data import Client
from eolas_data.client import _should_strip_api_key

KEY = "vs_test_secret_key_do_not_leak_123"
API = "https://api.eolas.nz"


def _client() -> Client:
    return Client(api_key=KEY, base_url=API, max_retries=0)


def _sent_key(call) -> str | None:
    return call.request.headers.get("X-API-Key")


# ---------------------------------------------------------------------------
# The decision function
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "old,new,strip",
    [
        (f"{API}/v1/bulk/a/b", f"{API}/v1/bulk/a/b?freshness=monthly&format=parquet", False),
        (f"{API}/v1/x", "https://API.EOLAS.NZ/v1/y", False),  # host compare is case-insensitive
        (f"{API}/v1/x", "https://evil.example.com/x", True),
        (f"{API}/v1/x", "https://eolas-bulk.s3.amazonaws.com/x", True),
        (f"{API}/v1/x", "https://api.eolas.fyi/v1/x", True),  # legacy host is still another host
        (f"{API}/v1/x", "http://api.eolas.nz/v1/x", True),  # https -> http downgrade
        (f"{API}/v1/x", "https://api.eolas.nz:8443/v1/x", True),  # port change
        ("http://api.eolas.nz/v1/x", f"{API}/v1/x", False),  # http -> https upgrade, default ports
        ("http://api.eolas.nz:8080/v1/x", f"{API}/v1/x", True),
        (f"{API}/v1/x", "ftp://api.eolas.nz/x", True),
    ],
)
def test_should_strip_api_key(old, new, strip):
    assert _should_strip_api_key(old, new) is strip


# ---------------------------------------------------------------------------
# End to end through requests' redirect handling
# ---------------------------------------------------------------------------


@resp_lib.activate
def test_cross_host_redirect_strips_key_on_get():
    resp_lib.add(resp_lib.GET, f"{API}/v1/me", status=302,
                 headers={"Location": "https://other.example.com/me"})
    resp_lib.add(resp_lib.GET, "https://other.example.com/me", json={"plan": "pro"})
    assert _client().me() == {"plan": "pro"}
    assert _sent_key(resp_lib.calls[0]) == KEY
    assert _sent_key(resp_lib.calls[1]) is None


@resp_lib.activate
def test_cross_host_redirect_strips_key_on_bulk_stream():
    resp_lib.add(resp_lib.GET, f"{API}/v1/bulk/linz/nz_parcels", status=302,
                 headers={"Location": "https://cdn.example.net/nz_parcels.parquet"})
    resp_lib.add(resp_lib.GET, "https://cdn.example.net/nz_parcels.parquet",
                 body=b"PAR1....PAR1", headers={"X-Snapshot-Version": "1"})
    resp = _client()._raw_bulk_get("/v1/bulk/linz/nz_parcels",
                                   params={"freshness": "monthly", "format": "parquet"},
                                   stream=True)
    assert resp.raw.read() == b"PAR1....PAR1"
    assert _sent_key(resp_lib.calls[0]) == KEY
    assert _sent_key(resp_lib.calls[1]) is None


@resp_lib.activate
def test_cross_host_redirect_strips_key_on_head():
    resp_lib.add(resp_lib.HEAD, f"{API}/v1/bulk/linz/nz_parcels", status=307,
                 headers={"Location": "https://cdn.example.net/nz_parcels.parquet"})
    resp_lib.add(resp_lib.HEAD, "https://cdn.example.net/nz_parcels.parquet",
                 headers={"X-Snapshot-Version": "42"})
    sid = _client()._head_snapshot_version("/v1/bulk/linz/nz_parcels")
    assert sid == "42"
    assert _sent_key(resp_lib.calls[0]) == KEY
    assert _sent_key(resp_lib.calls[1]) is None


@resp_lib.activate
def test_key_stays_off_when_chain_returns_to_api_host():
    resp_lib.add(resp_lib.GET, f"{API}/v1/me", status=302,
                 headers={"Location": "https://other.example.com/bounce"})
    resp_lib.add(resp_lib.GET, "https://other.example.com/bounce", status=302,
                 headers={"Location": f"{API}/v1/me2"})
    resp_lib.add(resp_lib.GET, f"{API}/v1/me2", json={"plan": "pro"})
    _client().me()
    assert [_sent_key(c) for c in resp_lib.calls] == [KEY, None, None]


@resp_lib.activate
def test_same_host_https_redirect_keeps_key():
    # The real canonical bulk redirect: bare URL -> ?freshness=&format= on the same host.
    canonical = f"{API}/v1/bulk/linz/nz_parcels?freshness=monthly&format=parquet"
    resp_lib.add(resp_lib.GET, f"{API}/v1/bulk/linz/nz_parcels", status=302,
                 headers={"Location": canonical},
                 match=[matchers.query_string_matcher("")])
    resp_lib.add(resp_lib.GET, f"{API}/v1/bulk/linz/nz_parcels", body=b"PAR1PAR1",
                 match=[matchers.query_string_matcher("freshness=monthly&format=parquet")])
    resp = _client()._raw_bulk_get("/v1/bulk/linz/nz_parcels", stream=True)
    assert resp.status_code == 200
    assert [_sent_key(c) for c in resp_lib.calls] == [KEY, KEY]


@resp_lib.activate
def test_same_host_relative_redirect_keeps_key():
    resp_lib.add(resp_lib.GET, f"{API}/v1/me", status=301, headers={"Location": "/v1/me/"})
    resp_lib.add(resp_lib.GET, f"{API}/v1/me/", json={"plan": "pro"})
    _client().me()
    assert [_sent_key(c) for c in resp_lib.calls] == [KEY, KEY]


@resp_lib.activate
def test_https_to_http_downgrade_strips_key():
    resp_lib.add(resp_lib.GET, f"{API}/v1/me", status=302,
                 headers={"Location": "http://api.eolas.nz/v1/me"})
    resp_lib.add(resp_lib.GET, "http://api.eolas.nz/v1/me", json={"plan": "pro"})
    _client().me()
    assert _sent_key(resp_lib.calls[0]) == KEY
    assert _sent_key(resp_lib.calls[1]) is None


@resp_lib.activate
def test_key_never_logged(caplog):
    caplog.set_level(logging.DEBUG)  # root, urllib3, requests and eolas_data
    resp_lib.add(resp_lib.GET, f"{API}/v1/bulk/linz/nz_parcels", status=302,
                 headers={"Location": "https://cdn.example.net/f.parquet"})
    resp_lib.add(resp_lib.GET, "https://cdn.example.net/f.parquet", body=b"PAR1PAR1")
    resp_lib.add(resp_lib.GET, f"{API}/v1/me", status=302,
                 headers={"Location": "http://api.eolas.nz/v1/me"})
    resp_lib.add(resp_lib.GET, "http://api.eolas.nz/v1/me", status=401,
                 json={"detail": "Missing X-API-Key header"})
    c = _client()
    c._raw_bulk_get("/v1/bulk/linz/nz_parcels", stream=True)
    with pytest.raises(Exception) as excinfo:
        c.me()
    assert KEY not in caplog.text
    assert KEY not in str(excinfo.value)
    assert KEY not in repr(c)
