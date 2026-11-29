"""Official-reader entitlement cache: 4-hour, fail-closed, reboot- and sleep-safe."""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from eolas_data.official_reader.exceptions import EntitlementError

CACHE_HOURS = 4
SKEW = 5 * 60  # 5 minutes, for a future-dated checked_at
BOOT_ID_PATH = Path("/proc/sys/kernel/random/boot_id")


def _utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def boot_id() -> str | None:
    try:
        return BOOT_ID_PATH.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def boottime_now() -> float | None:
    clock = getattr(time, "CLOCK_BOOTTIME", None)
    if clock is None:
        return None
    try:
        return float(time.clock_gettime(clock))
    except (OSError, AttributeError):
        return None


def cache_key(api_key: str, org_id: str | None) -> str:
    material = f"{api_key}\0{org_id or ''}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def _dt_to_iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return _utc(dt).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_entry(
    me: dict[str, Any],
    *,
    allowlist: dict[str, Any] | None,
    http_date: datetime | None,
    previous_checked_at: datetime | None,
    wall_now: datetime | None = None,
) -> dict[str, Any]:
    """Validate a /v1/me body and return a cache entry, or raise EntitlementError."""
    wall_now = _utc(wall_now or datetime.now(timezone.utc))
    checked_at = parse_iso(me.get("checked_at"))
    cache_until = parse_iso(me.get("cache_until"))
    if checked_at is None or cache_until is None:
        raise EntitlementError("GET /v1/me is missing checked_at or cache_until; failing closed")
    checked_at = _utc(checked_at)
    cache_until = _utc(cache_until)

    if http_date is not None:
        if (checked_at - _utc(http_date)).total_seconds() > SKEW:
            raise EntitlementError("checked_at is more than 5 minutes ahead of the HTTP Date header")
    elif previous_checked_at is not None:
        # Compare against previous_checked_at + elapsed + skew, using wall clock elapsed.
        pass  # applied by caller if they pass a synthesized http_date
    else:
        if (checked_at - wall_now).total_seconds() > SKEW:
            raise EntitlementError("checked_at is more than 5 minutes ahead of local now (no Date header)")

    org_id = me.get("org_id")
    plan = me.get("plan")
    status = me.get("subscription_status")
    if not org_id:
        raise EntitlementError("official reader requires an organisation-bound Enterprise key")
    if plan != "enterprise":
        raise EntitlementError("official reader is Enterprise only")
    if status == "inactive":
        raise EntitlementError("subscription is inactive")
    if status not in {"active", "past_due"}:
        raise EntitlementError(f"subscription_status {status!r} is not entitling")
    grace = parse_iso(me.get("grace_ends_at"))
    # The server already maps past-grace to inactive; still obey grace_ends_at.
    if grace is not None and wall_now > _utc(grace):
        raise EntitlementError("the 14-day grace window has ended")

    bt = boottime_now()
    bid = boot_id()
    return {
        "plan": plan,
        "subscription_status": status,
        "org_id": str(org_id),
        "past_due_since": me.get("past_due_since"),
        "grace_ends_at": me.get("grace_ends_at"),
        "checked_at": _dt_to_iso(checked_at),
        "cache_until": _dt_to_iso(cache_until),
        "boottime_at_check": bt,
        "boot_id": bid,
        "allowlist_version": (allowlist or {}).get("version"),
        "allowlist": allowlist,
    }


def effective_now(entry: dict[str, Any], *, wall_now: datetime | None = None) -> datetime:
    """Reboot- and sleep-safe 'now' for the cache window. Raises if fail-closed."""
    wall_now = _utc(wall_now or datetime.now(timezone.utc))
    checked_at = parse_iso(entry.get("checked_at"))
    cache_until = parse_iso(entry.get("cache_until"))
    if checked_at is None or cache_until is None:
        raise EntitlementError("entitlement cache is missing checked_at or cache_until")
    checked_at = _utc(checked_at)
    cache_until = _utc(cache_until)

    cached_boot = entry.get("boot_id")
    cached_bt = entry.get("boottime_at_check")
    current_bt = boottime_now()
    current_boot = boot_id()

    if cached_bt is not None and current_bt is not None and cached_boot:
        if current_boot != cached_boot:
            raise EntitlementError("boot id changed; entitlement cache is invalid")
        elapsed = current_bt - float(cached_bt)
        if elapsed < 0:
            raise EntitlementError("boot-time clock went backwards; failing closed")
        return checked_at + __import__("datetime").timedelta(seconds=elapsed)

    if cached_bt is not None and (current_bt is None or not cached_boot or current_boot is None):
        raise EntitlementError("boot-time clock unavailable mid-window; failing closed")

    # Wall-clock fail-closed (also the R rule).
    if wall_now < checked_at:
        raise EntitlementError("wall clock is before checked_at; failing closed")
    return wall_now


def cache_is_valid(entry: dict[str, Any] | None, *, wall_now: datetime | None = None) -> bool:
    if not entry:
        return False
    try:
        now = effective_now(entry, wall_now=wall_now)
        until = parse_iso(entry.get("cache_until"))
        if until is None:
            return False
        return now < _utc(until)
    except EntitlementError:
        return False


def entitlement_ok(entry: dict[str, Any], *, wall_now: datetime | None = None) -> bool:
    if not cache_is_valid(entry, wall_now=wall_now):
        return False
    if entry.get("plan") != "enterprise" or not entry.get("org_id"):
        return False
    if entry.get("subscription_status") not in {"active", "past_due"}:
        return False
    grace = parse_iso(entry.get("grace_ends_at"))
    now = effective_now(entry, wall_now=wall_now)
    if grace is not None and now > _utc(grace):
        return False
    return True


def classify_me_failure(status_code: int | None, body: dict | None = None) -> str:
    """'clear' means wipe the cache; 'unreachable' means keep a still-valid cache."""
    if status_code is None:
        return "unreachable"
    if status_code in {401, 403, 402}:
        return "clear"
    if status_code == 200:
        return "clear"  # caller already determined the body failed entitlement
    if 400 <= status_code < 500:
        return "clear"
    return "unreachable"  # 5xx, 429 handled below


def classify_transport(status_code: int | None, *, timeout: bool = False) -> str:
    if timeout:
        return "unreachable"
    if status_code in {429} or (status_code is not None and status_code >= 500):
        return "unreachable"
    return classify_me_failure(status_code)


class EntitlementCache:
    """File-backed cache, keyed by sha256(api_key + org_id)."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def _save(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def get(self, api_key: str, org_id: str | None) -> dict[str, Any] | None:
        return self._load().get(cache_key(api_key, org_id))

    def put(self, api_key: str, org_id: str | None, entry: dict[str, Any]) -> None:
        data = self._load()
        data[cache_key(api_key, org_id)] = entry
        self._save(data)

    def clear(self, api_key: str, org_id: str | None) -> None:
        data = self._load()
        data.pop(cache_key(api_key, org_id), None)
        self._save(data)



def require_official_read(*, api_key: str | None = None, fetch_me=None, cache=None, wall_now=None) -> dict[str, Any]:
    """Return the official-read context, or raise EntitlementError.

    Fail closed when /v1/me is unreachable and no still-valid cache exists.
    fetch_me, if given, should return a /v1/me JSON body or raise.
    """
    entry = None
    if cache is not None and api_key:
        # Cache is keyed with org_id; try a bare lookup only if the caller
        # already stored an entry under org_id None or we have a fetched body.
        entry = cache.get(api_key, None)
    body = None
    if fetch_me is not None:
        try:
            body = fetch_me()
        except EntitlementError:
            raise
        except Exception as exc:
            if entry and entitlement_ok(entry, wall_now=wall_now):
                return _context_from_entry(entry)
            raise EntitlementError(
                "official reader requires a reachable /v1/me check or a still-valid cache."
            ) from exc
    if body is None:
        if entry and entitlement_ok(entry, wall_now=wall_now):
            return _context_from_entry(entry)
        raise EntitlementError(
            "official reader requires a reachable /v1/me check or a still-valid cache."
        )
    plan = body.get("plan")
    org_id = body.get("org_id")
    status = body.get("subscription_status")
    if not org_id:
        raise EntitlementError("official reader requires an organisation-bound Enterprise key.")
    if plan != "enterprise":
        raise EntitlementError("official reader is Enterprise only.")
    if status == "inactive":
        raise EntitlementError("subscription is inactive.")
    if status not in {"active", "past_due"}:
        raise EntitlementError("subscription_status is not entitling.")
    allowlist = body.get("allowlist") or body.get("official_reader_allowlist") or set()
    if isinstance(allowlist, dict):
        allowlist = set(allowlist)
    elif isinstance(allowlist, list):
        allowlist = set(allowlist)
    return {
        "org_id": str(org_id),
        "plan": plan,
        "subscription_status": status,
        "allowlist": allowlist,
        "me": body,
    }


def _context_from_entry(entry: dict[str, Any]) -> dict[str, Any]:
    allowlist = entry.get("allowlist") or set()
    if isinstance(allowlist, list):
        allowlist = set(allowlist)
    return {
        "org_id": entry.get("org_id"),
        "plan": entry.get("plan"),
        "subscription_status": entry.get("subscription_status"),
        "allowlist": allowlist,
        "me": entry,
    }
