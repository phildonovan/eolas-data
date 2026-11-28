"""Bounded retry with backoff for transient failures (review M-P1, 2026-11-28)."""

from __future__ import annotations

import datetime
from email.utils import format_datetime

import pytest
import responses as resp_lib

from eolas_data import Client
from eolas_data import client as client_mod
from eolas_data.client import _parse_retry_after
from eolas_data.exceptions import APIError, PlanError, RateLimitError

BASE = "https://api.eolas.nz"
URL = f"{BASE}/v1/datasets/nz_cpi"
OK = {"name": "nz_cpi"}


@pytest.fixture()
def sleeps(monkeypatch):
    rec: list[float] = []
    monkeypatch.setattr(client_mod, "_sleep", rec.append)
    return rec


@pytest.fixture()
def client():
    return Client("eolas_testkey123", base_url=BASE)


@resp_lib.activate
@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_transient_status_is_retried_then_succeeds(client, sleeps, status):
    resp_lib.add(resp_lib.GET, URL, status=status)
    resp_lib.add(resp_lib.GET, URL, status=status)
    resp_lib.add(resp_lib.GET, URL, json=OK, status=200)
    assert client.info("nz_cpi") == OK
    assert len(resp_lib.calls) == 3
    assert len(sleeps) == 2


@resp_lib.activate
def test_retries_are_bounded(client, sleeps):
    resp_lib.add(resp_lib.GET, URL, status=503, body="down")
    with pytest.raises(APIError) as exc:
        client.info("nz_cpi")
    assert exc.value.status_code == 503
    assert len(resp_lib.calls) == 4  # 1 try + 3 retries
    assert len(sleeps) == 3


@resp_lib.activate
def test_backoff_grows_and_is_jittered_and_capped(client, sleeps):
    resp_lib.add(resp_lib.GET, URL, status=502)
    with pytest.raises(APIError):
        client.info("nz_cpi")
    # attempt n waits in [ceiling/2, ceiling], ceiling = 0.5 * 2**n
    for n, wait in enumerate(sleeps):
        ceiling = min(client_mod._BACKOFF_MAX, client_mod._BACKOFF_BASE * 2**n)
        assert ceiling / 2 <= wait <= ceiling


@resp_lib.activate
def test_retry_after_seconds_is_honoured(client, sleeps):
    resp_lib.add(resp_lib.GET, URL, status=429, headers={"Retry-After": "7"})
    resp_lib.add(resp_lib.GET, URL, json=OK, status=200)
    assert client.info("nz_cpi") == OK
    assert sleeps == [7.0]


@resp_lib.activate
def test_retry_after_http_date_is_honoured(client, sleeps):
    when = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=12)
    resp_lib.add(
        resp_lib.GET, URL, status=503, headers={"Retry-After": format_datetime(when, usegmt=True)}
    )
    resp_lib.add(resp_lib.GET, URL, json=OK, status=200)
    assert client.info("nz_cpi") == OK
    assert len(sleeps) == 1 and 8 <= sleeps[0] <= 12


@resp_lib.activate
def test_retry_after_longer_than_cap_fails_fast(client, sleeps):
    resp_lib.add(resp_lib.GET, URL, status=429, headers={"Retry-After": "3600"})
    with pytest.raises(RateLimitError):
        client.info("nz_cpi")
    assert len(resp_lib.calls) == 1
    assert sleeps == []


@resp_lib.activate
def test_plan_refusal_429_is_not_retried(client, sleeps):
    resp_lib.add(
        resp_lib.GET,
        URL,
        status=429,
        json={"detail": "Your trial request allowance is used up."},
        headers={"X-Eolas-Error-Code": "trial_soft_cap"},
    )
    with pytest.raises(PlanError):
        client.info("nz_cpi")
    assert len(resp_lib.calls) == 1
    assert sleeps == []


@resp_lib.activate
@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_client_errors_are_not_retried(client, sleeps, status):
    resp_lib.add(resp_lib.GET, URL, status=status, json={"detail": "nope"})
    with pytest.raises(Exception):
        client.info("nz_cpi")
    assert len(resp_lib.calls) == 1


@resp_lib.activate
def test_non_idempotent_methods_are_not_retried(client, sleeps):
    resp_lib.add(resp_lib.POST, URL, status=503)
    resp = client._session.post(URL, json={})
    assert resp.status_code == 503
    assert len(resp_lib.calls) == 1
    assert sleeps == []


@resp_lib.activate
def test_head_is_retried(client, sleeps):
    resp_lib.add(resp_lib.HEAD, URL, status=503)
    resp_lib.add(resp_lib.HEAD, URL, status=200)
    assert client._session.head(URL).status_code == 200
    assert len(resp_lib.calls) == 2


@resp_lib.activate
def test_max_retries_zero_disables_retries(sleeps):
    c = Client("k", base_url=BASE, max_retries=0)
    resp_lib.add(resp_lib.GET, URL, status=503, body="down")
    with pytest.raises(APIError):
        c.info("nz_cpi")
    assert len(resp_lib.calls) == 1


@pytest.mark.parametrize(
    "value,expected",
    [("5", 5.0), ("0", 0.0), ("1.5", 1.5), ("-3", 0.0), ("", None), (None, None), ("soon", None)],
)
def test_parse_retry_after(value, expected):
    assert _parse_retry_after(value) == expected


def test_parse_retry_after_past_date_is_zero():
    assert _parse_retry_after("Wed, 21 Oct 2015 07:28:00 GMT") == 0.0
