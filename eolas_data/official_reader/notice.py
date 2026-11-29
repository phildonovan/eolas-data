"""Deterministic NOTICE text for an official-reader copy, from the allowlist."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

LICENCE_URIS = {
    "CC-BY 4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC BY 3.0 NZ": "https://creativecommons.org/licenses/by/3.0/nz/",
    "CC BY-ND 3.0 NZ": "https://creativecommons.org/licenses/by-nd/3.0/nz/",
    "CC BY-NC 4.0": "https://creativecommons.org/licenses/by-nc/4.0/",
}

_CC_BY = frozenset({"CC-BY 4.0", "CC BY 3.0 NZ"})
_RESTRICTED = frozenset({"CC BY-NC 4.0", "CC BY-ND 3.0 NZ", "Licence not confirmed"})


def licence_uri(licence: str) -> str | None:
    if licence in LICENCE_URIS:
        return LICENCE_URIS[licence]
    return None


def is_nd_licence(licence: str) -> bool:
    """True for CC BY-ND, not a substring match that would hit RBNZ text."""
    token = (licence or "").strip()
    if token == "CC BY-ND 3.0 NZ":
        return True
    parts = {p for p in token.replace("-", " ").split() if p}
    return "BY" in {p.upper() for p in parts} and "ND" in {p.upper() for p in parts} and "CC" in {p.upper() for p in parts}


def _licence_line(licence: str) -> str:
    uri = licence_uri(licence)
    if uri:
        return f"Licence: {licence} — {uri}"
    return f"Licence: {licence}"


def _source_statement(namespace: str, licence: str, attribution: str) -> str:
    if namespace == "linz":
        if (licence or "").strip() == "Licence not confirmed":
            return (
                "Contains data sourced from the LINZ Data Service "
                "(https://data.linz.govt.nz/); licence not confirmed."
            )
        uri = licence_uri(licence)
        if uri:
            return (
                "Contains data sourced from the LINZ Data Service "
                f"(https://data.linz.govt.nz/) licensed for reuse under {licence} ({uri})."
            )
        return (
            "Contains data sourced from the LINZ Data Service "
            f"(https://data.linz.govt.nz/) licensed for reuse under {licence}."
        )
    return f"Source: {attribution}"


def _changes_statement(
    table: str,
    licence: str,
    *,
    current_state_filter: str | None = None,
) -> str:
    if table.endswith("_changes"):
        return (
            "eolas has added change-tracking columns "
            "(`_eolas_seq`, `_eolas_op`, `_eolas_committed_at`, `_eolas_snapshot_id`)."
        )
    if is_nd_licence(licence):
        return "No changes (copied exactly)."
    if current_state_filter:
        return "eolas keeps version history (SCD2 columns)."
    return "Loaded into PostgreSQL by eolas; column names may be mapped."


def _redistribution_line(licence: str) -> str:
    if licence in _CC_BY:
        return "Redistribution permitted under the licence above; this NOTICE must travel with the data."
    return "Keep the credit and follow the stated terms."


def _watermark_line(snapshot_id: str | None, seq_floor, seq_high) -> str:
    if seq_floor is not None and seq_high is not None:
        return f"Snapshot / feed watermark: {seq_floor}..{seq_high}"
    if snapshot_id:
        return f"Snapshot / feed watermark: {snapshot_id}"
    return "Snapshot / feed watermark: unknown"


def compose_notice(
    *,
    namespace: str,
    table: str,
    licence: str,
    attribution: str,
    source_url: str | None = None,
    last_refreshed_at: str | None = None,
    snapshot_id: str | None = None,
    seq_floor: Any = None,
    seq_high: Any = None,
    current_state_filter: str | None = None,
    loaded_at: datetime | None = None,
) -> str:
    loaded_at = loaded_at or datetime.now(timezone.utc)
    if loaded_at.tzinfo is None:
        loaded_at = loaded_at.replace(tzinfo=timezone.utc)
    loaded = loaded_at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = [
        f"eolas official reader copy — {namespace}.{table}",
        f"Attribution: {attribution}",
        _licence_line(licence),
        _source_statement(namespace, licence, attribution),
    ]
    if source_url:
        lines.append(f"Source URL: {source_url}")
    lines.append(f"Data as of: {last_refreshed_at or 'unknown'}")
    lines.append(f"Changes: {_changes_statement(table, licence, current_state_filter=current_state_filter)}")
    lines.append(_watermark_line(snapshot_id, seq_floor, seq_high))
    lines.append(f"Loaded: {loaded} by the official eolas reader (https://eolas.nz)")
    lines.append(_redistribution_line(licence))
    return "\n".join(lines) + "\n"
