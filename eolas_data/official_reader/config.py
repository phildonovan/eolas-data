"""Store selection: EOLAS_STORE plus a connection URI from env or config.json."""

from __future__ import annotations

import json
import os
from pathlib import Path

from eolas_data.official_reader.exceptions import StoreConfigError

_CONFIG = Path.home() / ".eolas" / "config.json"


def _read_config() -> dict:
    try:
        return json.loads(_CONFIG.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def resolve_store(*, store: str | None = None, uri: str | None = None) -> tuple[str, str | None]:
    cfg = _read_config()
    kind = (store or os.environ.get("EOLAS_STORE") or cfg.get("store") or "file").strip().lower()
    conn = uri or os.environ.get("EOLAS_POSTGRES_URI") or os.environ.get("EOLAS_DATABASE_URI") or cfg.get("postgres_uri") or cfg.get("database_uri")
    if kind == "postgres" and not conn:
        raise StoreConfigError(
            "EOLAS_STORE is postgres but no connection URI was set. "
            "Set EOLAS_POSTGRES_URI (or postgres_uri in ~/.eolas/config.json). "
            "The official reader will not fall back to ~/.cache/eolas."
        )
    return kind, conn


def resolve_schema(*, schema: str | None = None) -> str:
    cfg = _read_config()
    value = (
        schema
        or os.environ.get("EOLAS_OFFICIAL_SCHEMA")
        or cfg.get("official_schema")
        or "public"
    )
    return str(value).strip() or "public"
