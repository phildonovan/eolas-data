# Changelog

All notable changes to `eolas-data` are recorded here. This project follows
[Semantic Versioning](https://semver.org/).

## 1.16.1

### Catalogue

- Refreshed the dataset-name snapshot from 1,942 to 2,225 datasets
  (19 December 2026). 283 datasets were added and none removed, which clears
  the catalog drift reported in #28. 1.16.0 did not reach PyPI because the
  publish workflow's snapshot check failed on that drift.

## 1.16.0

A minor release because `--json` on list commands changed its output format
(see Changed).

### Fixed

- `eolas datasets list --json` and `eolas datasets preview --json` no longer
  crash with `ValueError: The truth value of an empty array is ambiguous`
  when a row contains a list, a NumPy array, or an empty array. `pd.isna()`
  on those values returns an array, and the CLI used that array as a
  boolean. Scalar NaN, NA, and NaT still become JSON `null`.

### Changed

- **Behaviour change.** `--json` on list commands (`datasets list`,
  `datasets preview`, `schedule list`) now prints one JSON array instead of
  newline-delimited JSON. This matches
  `eolas datasets list --json | jq '.[].name'`. Scripts that parsed `--json`
  as NDJSON should pass `--ndjson` or `--jsonl`. An empty list is `[]` with
  `--json`, and no stdout with `--ndjson`. `datasets info` and `integrate`
  already printed one JSON object; `--json` and `--ndjson` both still do.
  `eolas get --format json` was already a JSON array and is unchanged.
- CLI help no longer hard-codes a dataset count (`1,400+`). The catalogue
  changes, so the help text describes it without a number.

### Documentation

- `Client.geonet()` now says that eolas withdrew the GeoNet datasets from the
  catalogue on 4 October 2026, matching the R client and docs.eolas.nz. The
  method is unchanged and kept for backward compatibility.

### Catalogue

- Refreshed the dataset-name snapshot from 1,539 to 1,942 datasets
  (9 December 2026). 403 datasets were added and none removed (#26).

## 1.15.1

### Security

- The client no longer sends your `X-API-Key` header when a request is
  redirected to a different host, or from https to http on the same host.
  `requests` only strips `Authorization` on redirects, so before this fix a
  custom header would have followed a redirect anywhere. The guard sits on the
  client's session, so it covers every request: JSON calls, `HEAD` snapshot
  checks, and streamed bulk downloads. A redirect on the same host over https,
  such as the canonical bulk redirect, still carries the key. Once the key is
  dropped in a redirect chain it stays off for the rest of that chain. No eolas
  endpoint redirects off `api.eolas.nz` today, so this is a hardening fix
  rather than a response to a leak.

## 1.15.0

### Added

- Official Enterprise reader: a Postgres store behind `get()`, selected with
  `EOLAS_STORE=postgres` and `EOLAS_POSTGRES_URI` (or `postgres_uri` in
  `~/.eolas/config.json`). If the store is postgres and the URI is missing, the
  client fails clearly and does not fall back to the file library. The driver
  is an optional extra: `pip install eolas-data[postgres]`.
- Allowlist credits, a copy-exact path for CC BY-ND tables, deterministic
  identifier mapping for names over 63 bytes, and a `/changes` feed loader
  (page size 50000) for the three LINZ change feeds.
- Entitlement cache for official reads: a live org-bound Enterprise key, a
  4-hour cache, and fail-closed behaviour on clock rollback, reboot, or a
  boot-time clock that becomes unavailable mid-window.
- Live Postgres write and read path: snapshot replace via COPY, catalog
  writes (manifest and attributions, including the stored NOTICE), SQL
  pushdown of `start` / `end` / `limit` on `get()`, no 10,000-row or
  50,000-row live cap on a customer's own snapshot, and a `/changes` writer
  that uses plain INSERT on staging, `ON CONFLICT DO NOTHING` on refresh,
  and `pg_advisory_xact_lock` keyed on schema and table. `get()` resolves
  physical names through the manifest.

`sync_bulk` and `get_local` are unchanged and are not Enterprise-gated.


## 1.14.2

### Changed

- Author is now Phil Donovan <phil@eolas.nz>.
- Dropped the `australia` keyword from the PyPI listing.

## 1.14.1

### Added

- **Automatic retries.** Read-only requests (GET/HEAD) that get HTTP 429, 500,
  502, 503 or 504 are retried up to 3 times with exponential backoff and jitter.
  `Retry-After` is honoured, as seconds or as an HTTP date. A wait longer than 30
  seconds is not waited out: the error is raised straight away. Plan refusals
  (`trial_soft_cap`, `trial_expired`, `bulk_not_in_plan`) are never retried, and
  nothing that changes data is retried. Use `Client(max_retries=0)` to turn it off.
- **`py.typed`** marker, so type checkers use the package's type hints and
  dataset-name `Literal`s.
- **`python -m eolas_data._regen_names --check`** exits non-zero when the
  dataset-name snapshot is out of date. It runs in the pre-release gate, the
  publish workflow and `scripts/preflight.sh`, so a release can no longer ship a
  stale snapshot. Both modes now print the names added and removed.

### Changed

- **Dataset-name snapshot refreshed** (2026-11-28, 1,539 datasets). 9 names added
  (`acc_sports_injury_data`, `acc_treatment_and_rehabilitation_service_costs`,
  `ecan_tsunami_blue_zones`, `nz_addresses_changes`, `nz_building_outlines_changes`,
  `nz_geographic_areas_table_2025`, `nz_geographic_areas_table_2026`,
  `nz_meshblock_higher_geographies_2026`, `nz_property_titles_changes`) and 7
  retired names removed (`gas_monthly_stats`, `geonet_quakes_recent`,
  `geonet_strong_motion_sensors`, `geonet_volcanic_alert_levels`,
  `jobs_online_monthly`, `oil_monthly_stats`, `rental_bonds_by_tla`).
- The `dev` extra now includes `keyring`, so `pip install -e ".[dev]"` runs the
  test suite.
- Package description, keywords and CLI/MCP help say "data API" (not "statistical
  data API"), and no longer say "Australia on roadmap".

### Fixed

- **API key file is private from the moment it exists.** `eolas auth set-key` (and
  the config-file writes for `library_dir`) now create `~/.eolas/config.json` with
  mode 0600 instead of writing it and then running `chmod`, and tighten a file
  that already existed with wider permissions.

## 1.14.0

### Added

- **Pro trial notices.** The server's `X-Eolas-Notice` header (trial row cap and
  end date, "large pulls are paginated and slow on trial", Free-plan sunset) is
  now shown once per `Client` as a `PlanNotice` warning (a `UserWarning`
  subclass). Silence it with
  `warnings.filterwarnings("ignore", category=eolas_data.PlanNotice)`.
- **`Client.me()`** returns the calling key's plan and limits from `GET /v1/me`.
- **`eolas auth set-key` / `save-key`** print your plan and any trial notice after
  saving. This is best effort: offline it is skipped silently, and
  `EOLAS_NO_NOTICE=1` turns it off.
- **`PlanError`** (subclass of `APIError`, with `.code` and `.upgrade_url`) is
  raised for plan refusals. `bulk_not_in_plan` (403) means bulk and `/changes`
  aren't in the trial. `trial_expired` (402) means the trial has ended and
  metadata still works. `trial_soft_cap` (429) means the trial allowance is used
  up. Existing `except APIError` handlers still catch it.

### Changed

- **README and PyPI description match the current plans.** They described the
  retired Free plan ("10 requests/month"). They now describe the 14-day Pro trial
  (no card, 50,000 rows per request, about 1,000 requests, no bulk or `/changes`)
  and Pro at NZD $49/month.
- **"Datasets", not "series".** The `search()` docstring calls eolas datasets
  "datasets". (#17)

## 1.13.0

### Changed

- **Default API host is `https://api.eolas.nz`.** `Client()`, the CLI, and the
  MCP health check use it. `https://api.eolas.fyi` still serves; pass
  `base_url=` or set `EOLAS_BASE_URL` before import to keep using it.
  Signup, pricing, and docs links in errors and the README point at `eolas.nz`.
  Mail still uses `support@eolas.fyi`.

### Fixed

- **Plan-cap truncation is now visible.** `Client.get()` / `download()` read the
  server's `X-Eolas-Truncated` / `X-Plan-Row-Cap` headers. A capped response now
  emits a `UserWarning`, stamps `eolas_meta["truncated"]` / `["row_cap"]`, flags
  `TRUNCATED` in the repr, and says explicitly that `limit=N` on a capped slice is
  the latest N *within* that file-order slice, not the dataset's most recent N.
  Previously the 50k Free-plan slice was returned silently as if it were the whole
  table. (C22)
- **`sync_bulk()` stamps the snapshot actually received.** The sidecar and
  `SyncResult.current_snapshot_id` now come from `X-Snapshot-Version` on the final
  GET response (after any 302 to the monthly artifact), not from the HEAD, which
  reports the live id even when the live artifact is not materialised. A redirect
  that lands on the artifact already on disk is reported as `unchanged` with no
  body download. New `SyncResult.freshness_resolved` and sidecar
  `head_snapshot_id` / `freshness_resolved` fields. (C23)
- **Client mirror of the live-data 413 guard matches the server rule (2026-08-30).**
  On a >100,000-row or geometry table with no `start`/`end` date filter the API
  now serves a live pull only as a slice of `0 < limit <= 10,000` rows without
  `dimensions`; `limit=None`, `limit=0` and anything larger are refused alike (a
  positive `limit` was never a server-side back door). `Client._live_pull_blocked()`
  gains `limit=` / `dimensions=` and the new `_live_slice_allowed()` encodes the
  exception, so `get(name, limit=50_000)` on such a table is served from the bulk
  cache and trimmed client-side instead of 413ing; `dimensions` still forces the
  live path and needs a date filter there. `download()` docs corrected: only
  `1..10_000` is accepted on those tables. (C2/C3 client mirror)

## 1.12.1

### Fixed

- **`[mcp]` extra unbreakable install.** Pinned `mcp>=1.0,<2` — `mcp 2.0.0` removed
  `mcp.server.fastmcp`, so `eolas_data.mcp_server`'s `from mcp.server.fastmcp import
  FastMCP` (hence `eolas-mcp`) failed to import under the unbounded `mcp>=1.0`. (1.12.0
  was tagged but never published — its build failed on exactly this; 1.12.1 supersedes it.)

### Added

- **`observation_frequency` in dataset metadata.** `Client.info()` / the metadata
  attached to fetched frames now surfaces the dataset's **observation frequency** —
  the grain of each row's time axis (`quarterly`, `monthly`, `annual`, …), distinct
  from `refresh_cadence` (the source *publish* cadence). E.g. `nz_cpi` is
  `observation_frequency="quarterly"` but `refresh_cadence="monthly"`. `null` for
  non-time-series datasets. (Server-side field added in eolas #193.)

## 1.11.0

### Added

- **`pivot_longer()` / `pivot_wider()` — client-side long/wide reshape.** Explicit,
  module-level functions (never called automatically by `Client.get()`). They read the
  new server-side `layout` metadata (`long`/`wide`/`feature`/`entity` + id/value/measure
  columns) and **refuse rather than guess**: a `ReshapeError` when a table has no layout
  metadata, or a `feature`/`entity` layout, or a geometry column present. `pivot_longer`
  reattaches each measure's `series_id` on the melt; `pivot_wider` raises on non-unique
  keys instead of silently collapsing. Both re-declare the reshaped frame's new layout so
  `longer`↔`wider` round-trips. Re-aligns the version line with `eolas` (R) at 1.11.0.

## 1.10.0

### Added

- **MCP server (`eolas-mcp`) — now actually present.** `eolas_data/mcp_server.py`
  exposes the client as Model Context Protocol tools over stdio for agent hosts
  (Claude Desktop, Cursor, Grok): `eolas_health`, `eolas_search`, `eolas_info`,
  `eolas_get`, `eolas_download`, `eolas_sync`. A thin wrapper — all HTTP, auth,
  CDC routing and error mapping stay in `Client`. Agent-safe caps: `eolas_get`
  is hard-limited to 500 rows and `eolas_search` to 50, so nothing streams a
  multi-million-row table into a model's context. Install with
  `pip install eolas-data[mcp]`; run `eolas-mcp` or `python -m eolas_data.mcp_server`.

### Fixed

- **The `[mcp]` extra and `eolas-mcp` entry point have been broken since 1.3.22.**
  `pyproject.toml` declared both, but the `eolas_data.mcp_server` module was never
  committed — so `pip install eolas-data[mcp]` created an `eolas-mcp` command that
  failed with `ModuleNotFoundError` on every release from 1.3.22 to 1.9.1.
  Verified against a clean install of the published 1.9.1 wheel. This release
  ships the module the packaging has been promising.

## 1.9.1

### Changed

- **`geometry=False` now skips the column at READ time, not after.** 1.9.0 read
  the whole Parquet — WKT included — and dropped the column afterwards, paying
  the full parse and peak memory for data discarded a line later. `get_local()`
  now passes `columns=` to `pd.read_parquet()`, so those column chunks are never
  decoded, and it deliberately avoids `gpd.read_parquet()` (which would
  materialise shapely geometry we are about to throw away). `get()` passes the
  flag down rather than applying it to the result.

  Geometry is typically ~95% of a spatial layer's bytes: `geometry_wkt` is 262 of
  275 MB in `linz.nz_building_outlines`.

- `get_local()` gains a `geometry` argument, mirroring `get()`.

### Unchanged (deliberately)

- What gets downloaded. One cached artifact still serves both variants, so
  upgrading a non-spatial read back to spatial re-reads the same local file with
  no re-download. A test asserts the cache file is byte-identical after a
  `geometry=False` read. Reducing the *download* is a separate design question —
  see `docs/geometry-fetch-design-2026-07-22.md` in the eolas repo.

## 1.9.0

> Version jumps 1.4.0 -> 1.9.0. PyPI versions 1.5.0-1.8.0 were uploaded in May
> 2026 and later yanked; yanked filenames are permanently reserved, so those
> numbers can never be published again. The 1.9.0 jump clears the band for good.
> The R client moves to 1.9.0 at the same time so the two stay aligned.


### Added

- **`geometry=False` on `get()`** — omit the `geometry_wkt` column. Two-thirds of
  eolas datasets (1017/1536) carry geometry, and on TA/RC boundary tables the WKT
  dwarfs the attributes. The column is projected away at the API's storage layer,
  so it is never read from S3 or transferred — this cuts I/O, not just payload.
  Responses carry `X-Eolas-Geometry-Omitted: true`.

### Changed

- **Whole-dataset pulls of small spatial tables stay on the live path when
  `geometry=False`.** Geometry was one of the two triggers for the API's
  large-dataset (413) guard, so `get("some_boundary_table")` was transparently
  diverted to a bulk download. The client now mirrors the server's relaxed guard.
  The row-count trigger is unchanged — dropping a column doesn't reduce row count.

### Fixed

- **`geometry=False` is now honoured on the bulk-routed path.** A spatial table
  over the 100k-row threshold stays "blocked" even with `geometry=False`, so
  `get()` routes it to the bulk cache — which has no server-side projection. The
  flag was dropped at that hand-off, so the caller silently received the full
  geometry-bearing file and, with `as_geo=None`, an auto-converted GeoDataFrame.
  Found in peer review.
- **The in-memory response cache now keys on `geometry`.** Without it,
  `get(x)` and `get(x, geometry=False)` shared a cache key, so whichever ran
  second silently returned the other's shape (a whole column different). Only
  reachable with `Client(cache=True)`.

## 1.4.0

### Added

- **`Client.preview(name)`** — up to 10 sample rows via the unauthenticated
  `/preview` endpoint. No API key required, no rate-limit cost, geometry hidden.
  `eolas datasets preview` now uses it instead of burning an authenticated,
  rate-limited `/data` call (DRIFT-5).
- **`dimensions=` filter on `get()`** and `eolas get --dimensions` — a
  case-insensitive substring filter on dimension columns, applied server-side on
  the live `/data` path (the filter was live in prod but exposed by no client;
  DRIFT-4).

## 1.3.22

Network-hardening + correctness release, addressing findings from the
2026-07-05 client-library audit.

### Fixed

- **Request timeouts everywhere (EH-1).** Every HTTP call now carries a default
  `(10, 300)` second (connect, read) timeout via a session subclass. A
  black-holed connection raises instead of hanging the caller forever. Override
  with `Client(timeout=...)`.
- **Clean errors on transport failures (EH-2).** Connection refused / DNS /
  timeout / reset now surface as `EolasError("Network error talking to
  api.eolas.fyi: ...")` instead of a raw urllib3 traceback. The CLI's existing
  error handler renders them cleanly.
- **Atomic downloads (EH-5).** `download()` / `download_bulk()` write to a temp
  file and atomically rename on success, and verify bytes received against
  `Content-Length`. An interrupted or truncated download now leaves **no file**
  at the final path instead of a silent partial.
- **`get()` no longer degrades a bulk failure to a misleading 413 (EH-3).** The
  auto-route swallow is narrowed to the routing decision; a real failure in the
  bulk path now propagates instead of falling through to "use bulk download".
- **Arrow negotiation no longer masks real errors (EH-7).** An auth/404/429
  during the Arrow attempt now propagates immediately, without the bogus "Arrow
  IPC unavailable" nag and without re-sending the failed request as JSON. Only a
  non-Arrow 200 or a genuine pyarrow/IPC decode error downgrades the session.
- **Watermark floor parsed correctly (DRIFT-2).** The HTTP 410 re-baseline
  response nests its fields under `detail`; `WatermarkExpired.min_available_seq`
  was always 0. Now read from the correct level with a top-level fallback.
- **No more pandas-3 warning on every `get()` (PY-3).** Metadata accessors are
  set via `object.__setattr__`, bypassing the pandas 3 `UserWarning`.
- **Orphaned partial downloads are swept (PY-5).** `*.eolas-tmp-*` files >24h
  old are cleaned on download start; a full `cache_clear()` removes them all.
- **`download()` docstring corrected (PY-1).** It no longer claims to work for
  "all datasets" — it is the live path and 413s on whole-dataset pulls of
  large/geo tables; use `get()` or `download_bulk()` there.
- **`eolas datasets list` no longer renders a blank ghost column (CLI-1).** On
  narrow (<100 col) terminals the title column is dropped with a hint instead of
  being squeezed to zero width.
- **Bulk-download docs corrected (DRIFT-3).** `download_bulk()` / the CLI
  `--freshness` help no longer claim Free plans get monthly bulk — bulk is
  Pro/Enterprise and Free keys receive HTTP 402.

### Changed

- **Single-sourced version (REL-1).** `__version__` is read from installed
  distribution metadata, so it can never drift from `pyproject.toml` again
  (shipped 1.3.21 previously self-reported 1.3.20). The publish workflow asserts
  the installed `__version__` equals the release tag.
- **`merge_changes` is now a public export (DRIFT-6)** — added to `__all__`.
