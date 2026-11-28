import pytest


@pytest.fixture(autouse=True)
def _no_plan_notice_lookup(monkeypatch):
    """`eolas auth set-key` looks up /v1/me for a plan notice; keep tests offline."""
    monkeypatch.setenv("EOLAS_NO_NOTICE", "1")


@pytest.fixture(autouse=True)
def _no_retry_sleep(monkeypatch):
    """Retries back off between attempts; never really sleep in unit tests."""
    monkeypatch.setattr("eolas_data.client._sleep", lambda _s: None)
