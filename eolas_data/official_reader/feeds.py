"""Load and refresh allowlisted /changes feeds, page by page, at limit=50000."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from eolas_data.official_reader.exceptions import LoadError

PAGE_LIMIT = 50_000
ANCHOR_LIMIT = 1
BUSY_RETRIES = 5


class FeedPageError(LoadError):
    def __init__(self, table: str, message: str, *, status: int | None = None):
        super().__init__(f"{table}: {message}")
        self.table = table
        self.status = status


@dataclass
class FeedPage:
    rows: list[dict[str, Any]]
    status: int
    seq_high: int | None
    seq_floor: int | None
    row_count: int | None
    truncated: bool | None
    retry_after: int | None = None
    since_seq: int = 0


@dataclass
class FeedManifest:
    seq_floor: int | None = None
    seq_high: int | None = None  # watermark W
    anchor_seq: int | None = None
    anchor_committed_at: str | None = None
    anchor_snapshot_id: str | None = None


class FeedTransport(Protocol):
    def get_changes(self, base: str, *, since_seq: int, limit: int) -> FeedPage: ...


def _null_safe_eq(a, b) -> bool:
    return a == b  # Python None == None; equivalent to IS NOT DISTINCT FROM for scalars


def map_feed_path(dataset_id: str) -> tuple[str, str]:
    """Map linz.<base>_changes to (namespace, base)."""
    if "." in dataset_id:
        ns, _, table = dataset_id.partition(".")
    else:
        ns, table = "linz", dataset_id
    if not table.endswith("_changes"):
        raise LoadError(f"{dataset_id} is not a _changes feed")
    return ns, table[: -len("_changes")]


def parse_truncated(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s == "true":
        return True
    if s == "false":
        return False
    return None


def should_reset_on_floor(stored: FeedManifest, page: FeedPage) -> bool:
    if stored.seq_floor is None or page.seq_floor is None:
        return False
    return page.seq_floor < stored.seq_floor


def should_reset_on_head_fell(since_seq: int, page: FeedPage, *, is_full_reload: bool) -> bool:
    if is_full_reload:
        return False
    if page.seq_high is None:
        return False
    return page.seq_high < since_seq


class FeedSession:
    """Page-by-page first load and refresh, with reset and no-op rules."""

    def __init__(
        self,
        transport: FeedTransport,
        *,
        allowlisted: Callable[[str], bool],
        is_entitled: Callable[[], bool],
    ):
        self.transport = transport
        self.allowlisted = allowlisted
        self.is_entitled = is_entitled

    def _get(self, base: str, *, since_seq: int, limit: int) -> FeedPage:
        attempts = 0
        while True:
            page = self.transport.get_changes(base, since_seq=since_seq, limit=limit)
            if page.status == 503 and page.retry_after is not None:
                attempts += 1
                if attempts > BUSY_RETRIES:
                    raise FeedPageError(base, "busy 503 retried 5 times", status=503)
                continue
            return page

    def _require_ok(self, dataset_id: str, base: str, page: FeedPage) -> None:
        if page.status == 410:
            raise FeedPageError(base, "watermark_expired", status=410)
        if page.status == 413:
            raise FeedPageError(base, "page window exceeded the hard cap (413)", status=413)
        if page.status == 404:
            raise FeedPageError(base, "feed not found (404)", status=404)
        if page.status == 403:
            raise FeedPageError(base, "changes 403", status=403)
        if page.status != 200:
            raise FeedPageError(base, f"HTTP {page.status}", status=page.status)

    def first_load(self, dataset_id: str, writer) -> FeedManifest:
        if not self.allowlisted(dataset_id):
            raise LoadError(f"feed {dataset_id} is not on the official-reader allowlist")
        if not self.is_entitled():
            raise LoadError(f"not entitled to load {dataset_id}")
        _, base = map_feed_path(dataset_id)
        return self._full_reload(dataset_id, base, writer)

    def _full_reload(self, dataset_id: str, base: str, writer) -> FeedManifest:
        writer.begin_staging()
        try:
            return self._full_reload_inner(dataset_id, base, writer)
        except Exception:
            writer.rollback()
            raise

    def _full_reload_inner(self, dataset_id: str, base: str, writer) -> FeedManifest:
        since = 0
        prev_high = None
        first_floor = None
        last_high = None
        last_rows: list[dict] = []
        while True:
            page = self._get(base, since_seq=since, limit=PAGE_LIMIT)
            # During a full reload, early pages below an old watermark do not trigger a reset.
            self._require_ok(dataset_id, base, page)
            if first_floor is None:
                first_floor = page.seq_floor
            if prev_high is not None and page.seq_high is not None and page.seq_high <= prev_high:
                writer.rollback()
                raise FeedPageError(base, "Seq-High did not strictly increase within the run")
            writer.insert_staging(page.rows)  # plain INSERT; duplicates fail loudly
            last_rows = page.rows
            last_high = page.seq_high
            prev_high = page.seq_high if page.seq_high is not None else prev_high
            if page.truncated is False:
                break
            if page.seq_high is None:
                writer.rollback()
                raise FeedPageError(base, "missing X-Eolas-Seq-High")
            since = page.seq_high
        manifest = FeedManifest(seq_floor=first_floor, seq_high=last_high)
        if last_rows and last_high is not None:
            anchor = next((r for r in last_rows if r.get("_eolas_seq") == last_high), last_rows[-1])
            manifest.anchor_seq = anchor.get("_eolas_seq")
            manifest.anchor_committed_at = anchor.get("_eolas_committed_at")
            manifest.anchor_snapshot_id = anchor.get("_eolas_snapshot_id")
        writer.swap_staging(manifest)
        return manifest

    def refresh(self, dataset_id: str, stored: FeedManifest, writer) -> FeedManifest:
        if not self.allowlisted(dataset_id):
            raise LoadError(f"feed {dataset_id} is not on the official-reader allowlist")
        if not self.is_entitled():
            raise LoadError(f"not entitled to load {dataset_id}")
        _, base = map_feed_path(dataset_id)
        w = stored.seq_high if stored.seq_high is not None else 0
        # W=0: skip the anchor check (since_seq=-1 is rejected) and full reload.
        if w == 0 or stored.anchor_seq is None:
            return self._full_reload(dataset_id, base, writer)
        try:
            if not self._anchor_ok(base, stored, w):
                return self._full_reload(dataset_id, base, writer)
        except FeedPageError as exc:
            if exc.status == 410:
                return self._full_reload(dataset_id, base, writer)
            raise
        return self._append(dataset_id, base, stored, writer, start_since=w)

    def _anchor_ok(self, base: str, stored: FeedManifest, w: int) -> bool:
        # W=1 sends since_seq=0, which never 410s.
        since = w - 1
        page = self._get(base, since_seq=since, limit=ANCHOR_LIMIT)
        if page.status == 410:
            raise FeedPageError(base, "watermark_expired", status=410)
        if page.status != 200:
            raise FeedPageError(base, f"anchor check HTTP {page.status}", status=page.status)
        if not page.rows:
            return False
        row = page.rows[0]
        return (
            row.get("_eolas_seq") == w
            and _null_safe_eq(row.get("_eolas_committed_at"), stored.anchor_committed_at)
            and _null_safe_eq(row.get("_eolas_snapshot_id"), stored.anchor_snapshot_id)
        )

    def _append(self, dataset_id: str, base: str, stored: FeedManifest, writer, *, start_since: int) -> FeedManifest:
        writer.begin_refresh()
        since = start_since
        prev_high = None
        first = True
        last_page = None
        try:
            while True:
                page = self._get(base, since_seq=since, limit=PAGE_LIMIT)
                last_page = page
                if page.status == 410:
                    writer.rollback()
                    return self._full_reload(dataset_id, base, writer)
                if should_reset_on_floor(stored, page) or should_reset_on_head_fell(since, page, is_full_reload=False):
                    writer.rollback()
                    return self._full_reload(dataset_id, base, writer)
                self._require_ok(dataset_id, base, page)
                if prev_high is not None and page.seq_high is not None and page.seq_high <= prev_high:
                    writer.rollback()
                    raise FeedPageError(base, "Seq-High did not strictly increase within the run")
                # No-op refresh: single page, row-count 0, truncated false, Seq-High == since.
                if (
                    first
                    and (page.row_count == 0 or not page.rows)
                    and page.truncated is False
                    and page.seq_high == since
                ):
                    writer.rollback()  # nothing to commit; leave previous copy
                    return stored
                writer.append_refresh(page)  # ON CONFLICT DO NOTHING + row-count reconcile
                first = False
                prev_high = page.seq_high if page.seq_high is not None else prev_high
                if page.truncated is False:
                    break
                if page.seq_high is None:
                    writer.rollback()
                    raise FeedPageError(base, "missing X-Eolas-Seq-High")
                since = page.seq_high
            manifest = FeedManifest(
                seq_floor=page.seq_floor if page.seq_floor is not None else stored.seq_floor,
                seq_high=page.seq_high,
            )
            if page.rows and page.seq_high is not None:
                anchor = next((r for r in page.rows if r.get("_eolas_seq") == page.seq_high), page.rows[-1])
                manifest.anchor_seq = anchor.get("_eolas_seq")
                manifest.anchor_committed_at = anchor.get("_eolas_committed_at")
                manifest.anchor_snapshot_id = anchor.get("_eolas_snapshot_id")
            else:
                manifest.anchor_seq = stored.anchor_seq
                manifest.anchor_committed_at = stored.anchor_committed_at
                manifest.anchor_snapshot_id = stored.anchor_snapshot_id
            writer.commit_refresh(manifest)
            return manifest
        except (FeedPageError, LoadError):
            writer.rollback()
            raise
