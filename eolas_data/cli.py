"""eolas — command-line interface for the eolas.nz data API.

Designed for two audiences:
- Humans typing in a terminal: rich tables, sensible defaults, --help everywhere.
- Shell scripts and AI agents: pass ``--json`` for one JSON document (a JSON
  array for lists) or ``--ndjson`` / ``--jsonl`` for one object per line.
  Distinct exit codes per error class, stable output schemas.

The CLI is a thin layer over the existing `eolas_data.Client`. All HTTP, retry,
auth, and error-mapping behaviour stays in the Python client — the CLI only
formats input and output.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

import signal
import time

from . import __version__
from . import schedule as _schedule
from .client import (
    BASE_URL,
    Client,
    SyncResult,
    _KEYRING_SERVICE,
    _KEYRING_USERNAME,
    _keyring_get,
)
from .library import _write_private_file, library_clear, library_set, library_status
from .exceptions import (
    APIError,
    AuthenticationError,
    BulkLicenceRestricted,
    BulkNotYetAvailable,
    BulkUpgradeRequired,
    ChangesLicenceRestricted,
    ChangesUpgradeRequired,
    EolasError,
    NotFoundError,
    RateLimitError,
)

CONFIG_DIR = Path.home() / ".eolas"
CONFIG_FILE = CONFIG_DIR / "config.json"

# Stable, distinct exit codes — useful for shell scripts and agents that branch
# on outcome. Documented in the README.
EXIT_OK = 0
EXIT_GENERIC = 1
EXIT_AUTH = 2
EXIT_RATE_LIMIT = 3
EXIT_NOT_FOUND = 4
EXIT_API = 5
EXIT_USAGE = 64  # convention from sysexits.h

app = typer.Typer(
    name="eolas",
    help=(
        "CLI for the eolas.nz data API. Browse and fetch "
        "official NZ data & geospatial datasets, plus OECD data for "
        "international comparisons. Pipes cleanly into jq, csvkit, etc."
    ),
    no_args_is_help=True,
    add_completion=True,
)
datasets_app = typer.Typer(help="Browse and inspect datasets.", no_args_is_help=True)
auth_app = typer.Typer(
    help="Manage your API key (env var, OS keyring, or ~/.eolas/config.json).",
    no_args_is_help=True,
)
schedule_app = typer.Typer(
    help="Schedule recurring fetches via cron (POSIX) or Task Scheduler (Windows).",
    no_args_is_help=True,
)
integrate_app = typer.Typer(
    help="Generate connector configs for third-party data-pipeline tools (Enterprise plan).",
    no_args_is_help=True,
)
library_app = typer.Typer(
    help="Manage the library directory where eolas data files are cached.",
    no_args_is_help=True,
)
app.add_typer(datasets_app, name="datasets")
app.add_typer(auth_app, name="auth")
app.add_typer(schedule_app, name="schedule")
app.add_typer(integrate_app, name="integrate")
app.add_typer(library_app, name="library")

# Errors go to stderr, data to stdout — important for piping.
err_console = Console(stderr=True)


# ────────────────────────────────────────────────────────────────────────────
# Auth resolution
# ────────────────────────────────────────────────────────────────────────────


def _load_api_key() -> str:
    """Resolve the API key. Precedence: env var → OS keyring → config file → empty."""
    v = os.getenv("EOLAS_API_KEY")
    if v:
        return v
    kr = _keyring_get()
    if kr:
        return kr
    if CONFIG_FILE.exists():
        try:
            return json.loads(CONFIG_FILE.read_text()).get("api_key", "")
        except (json.JSONDecodeError, OSError):
            return ""
    return ""


def _client(api_key: Optional[str] = None) -> Client:
    return Client(api_key=api_key or _load_api_key())


# ────────────────────────────────────────────────────────────────────────────
# Output helpers
# ────────────────────────────────────────────────────────────────────────────


def _json_option():
    """``--json``: one JSON document. List commands emit a JSON array."""
    return typer.Option(
        False,
        "--json",
        help="Emit one JSON document (a JSON array for lists).",
    )


def _ndjson_option():
    """``--ndjson`` / ``--jsonl``: one JSON object per line."""
    return typer.Option(
        False,
        "--ndjson",
        "--jsonl",
        help="Emit newline-delimited JSON (one object per line).",
    )


def _output_mode(json_out: bool, ndjson_out: bool) -> Optional[str]:
    """``json``, ``ndjson``, or None for a human table.

    The two flags cannot be combined.
    """
    if json_out and ndjson_out:
        _bail("--json and --ndjson/--jsonl are mutually exclusive", EXIT_USAGE)
    if ndjson_out:
        return "ndjson"
    if json_out:
        return "json"
    return None


def _dump_json(value) -> None:
    sys.stdout.write(json.dumps(value, default=str, ensure_ascii=False))
    sys.stdout.write("\n")


def _emit_ndjson(records) -> None:
    """Write one JSON object per line to stdout (no rich formatting)."""
    for r in records:
        _dump_json(r)


def _emit_records(records, mode: str) -> None:
    """Emit a sequence of records as a JSON array or as NDJSON."""
    if mode == "ndjson":
        _emit_ndjson(records)
        return
    _dump_json(list(records))


def _preview_display_frame(df, *, limit: int, max_cols: int = 8):
    """Recent rows + a readable column subset for wide tables."""
    import pandas as pd

    out = df
    if "date" in out.columns and len(out) > 0:
        out = out.tail(limit).reset_index(drop=True)
    cols = list(out.columns)
    prefer = [
        c
        for c in cols
        if c == "date"
        or c == "value"
        or "cpi_index" in c.lower()
        or c.lower().endswith("_ocr")
        or "ocr" in c.lower()
    ]
    picked: list[str] = []
    for c in prefer:
        if c in cols and c not in picked:
            picked.append(c)
    for c in cols:
        if len(picked) >= max_cols:
            break
        if c not in picked:
            picked.append(c)
    note = ""
    if len(cols) > len(picked):
        note = f" (showing {len(picked)} of {len(cols)} columns — use --json or get --format csv for all)"
    return out[picked], note


def _json_cell(value):
    """Make one DataFrame cell JSON-friendly.

    Scalar NaN / NA / NaT / None become ``None``. Lists and NumPy arrays stay
    lists (including empty ones). ``pd.isna`` on a list or array returns an
    array, and using that array as a boolean raises ``ValueError: The truth
    value of an empty array is ambiguous``.
    """
    import math

    import numpy as np
    import pandas as pd
    from pandas.api.types import is_list_like

    # Dicts are iterable, so pandas' is_list_like() is true for them. Handle
    # them first or the values would be dropped. Strings are list-like on
    # older pandas; keep those as scalars too.
    if isinstance(value, dict):
        return {str(key): _json_cell(item) for key, item in value.items()}
    if isinstance(value, (str, bytes, bytearray)):
        return value
    if isinstance(value, np.ndarray):
        return [_json_cell(item) for item in value.tolist()]
    if is_list_like(value):
        return [_json_cell(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return value
    # Only a scalar bool is a missing-value check. An array here means the
    # value was array-like and must not be used in a boolean context.
    if isinstance(missing, (bool, np.bool_)):
        return None if bool(missing) else value
    return value


def _row_to_dict(row) -> dict:
    """Convert a pandas Series row to a JSON-friendly dict (handles NaN)."""
    return {k: _json_cell(v) for k, v in row.items()}


def _exit_for(e: EolasError) -> int:
    """Map a client-library exception class to an exit code."""
    if isinstance(e, AuthenticationError):
        return EXIT_AUTH
    if isinstance(e, RateLimitError):
        return EXIT_RATE_LIMIT
    if isinstance(e, NotFoundError):
        return EXIT_NOT_FOUND
    if isinstance(e, APIError):
        return EXIT_API
    return EXIT_GENERIC


def _bail(msg: str, code: int = EXIT_GENERIC) -> None:
    err_console.print(f"[red]error:[/red] {msg}")
    raise typer.Exit(code=code)


# ────────────────────────────────────────────────────────────────────────────
# Top-level commands
# ────────────────────────────────────────────────────────────────────────────


@app.command()
def version() -> None:
    """Print the installed eolas-data version."""
    typer.echo(__version__)


@app.command()
def health() -> None:
    """Quick reachability check against api.eolas.nz/health."""
    import requests

    try:
        r = requests.get(f"{BASE_URL}/health", timeout=10)
        r.raise_for_status()
    except Exception as e:
        _bail(f"health check failed: {e}", EXIT_API)
    if not sys.stdout.isatty():
        sys.stdout.write(json.dumps(r.json()))
        sys.stdout.write("\n")
    else:
        Console().print(f"[green]ok[/green] {r.json()}")


# ────────────────────────────────────────────────────────────────────────────
# datasets subcommands
# ────────────────────────────────────────────────────────────────────────────


@datasets_app.command("list")
def datasets_list(
    source: Optional[str] = typer.Option(
        None, "--source", "-s", help="Filter by source, e.g. 'Stats NZ', 'OECD'."
    ),
    search: Optional[str] = typer.Option(
        None, "--search", help="Substring match against name or title."
    ),
    json_out: bool = _json_option(),
    ndjson_out: bool = _ndjson_option(),
    api_key: Optional[str] = typer.Option(
        None, "--api-key", envvar=None, help="Override resolved API key."
    ),
) -> None:
    """List datasets, optionally filtered by source or search term."""
    mode = _output_mode(json_out, ndjson_out)
    try:
        df = _client(api_key).list(source=source)
    except EolasError as e:
        _bail(str(e), _exit_for(e))

    if search:
        from .search import filter_datasets, maybe_cpi_guidance

        df = filter_datasets(df, search, source=None)
        note = maybe_cpi_guidance(search)
        if note and mode is None:
            Console(stderr=True).print(f"[dim]{note}[/dim]")

    if mode is not None:
        _emit_records((_row_to_dict(row) for _, row in df.iterrows()), mode)
        return

    console = Console()
    # At ~80 cols the two no_wrap columns squeeze the title column to zero width,
    # rendering a blank-headed ghost column (CLI-1). Below a threshold, drop the
    # title entirely and hint how to see it, mirroring the preview command.
    show_title = console.size.width >= 100
    table = Table(title=f"{len(df)} dataset{'' if len(df) == 1 else 's'}")
    table.add_column("name", style="cyan", no_wrap=True)
    table.add_column("source", style="magenta", no_wrap=True)
    if show_title:
        table.add_column("title", overflow="fold", min_width=20)
    for _, row in df.iterrows():
        cells = [str(row.get("name", "")), str(row.get("source", ""))]
        if show_title:
            title = str(row.get("title") or "")
            if len(title) > 80:
                title = title[:77] + "..."
            cells.append(title)
        table.add_row(*cells)
    console.print(table)
    if not show_title:
        Console(stderr=True).print(
            "[dim](title column hidden — widen the terminal or use --json)[/dim]"
        )


@datasets_app.command("info")
def datasets_info(
    name: str,
    json_out: bool = _json_option(),
    ndjson_out: bool = _ndjson_option(),
    api_key: Optional[str] = typer.Option(None, "--api-key"),
) -> None:
    """Show metadata for a single dataset."""
    mode = _output_mode(json_out, ndjson_out)
    try:
        meta = _client(api_key).info(name)
    except EolasError as e:
        _bail(str(e), _exit_for(e))

    # One record: --json and --ndjson are the same single JSON object.
    if mode is not None:
        _dump_json(meta)
        return

    table = Table(title=name, show_header=False, expand=False)
    table.add_column("field", style="cyan", no_wrap=True)
    table.add_column("value")
    for k, v in meta.items():
        if isinstance(v, (list, dict)):
            v = json.dumps(v, default=str)
        table.add_row(str(k), str(v))
    Console().print(table)


@datasets_app.command("preview")
def datasets_preview(
    name: str,
    limit: int = typer.Option(
        10, "--limit", "-n", min=1, max=10, help="Rows to preview (max 10)."
    ),
    json_out: bool = _json_option(),
    ndjson_out: bool = _ndjson_option(),
    api_key: Optional[str] = typer.Option(None, "--api-key"),
) -> None:
    """Preview up to 10 sample rows of a dataset.

    Uses the unauthenticated ``/preview`` endpoint: no rate-limit cost and no
    live-data query. For real data use ``eolas get``.
    """
    mode = _output_mode(json_out, ndjson_out)
    try:
        df = _client(api_key).preview(name, limit=limit)
    except EolasError as e:
        _bail(str(e), _exit_for(e))

    if mode is not None:
        _emit_records((_row_to_dict(row) for _, row in df.iterrows()), mode)
        return

    df, col_note = _preview_display_frame(df, limit=limit)
    table = Table(title=f"{name} (most recent {len(df)} rows){col_note}")
    for col in df.columns:
        table.add_column(str(col))
    for _, row in df.iterrows():
        table.add_row(*[("" if v is None else str(v)) for v in row.values])
    Console().print(table)


# ────────────────────────────────────────────────────────────────────────────
# get command — the heavy lifter (verb matches the Python client's client.get())
# ────────────────────────────────────────────────────────────────────────────


@app.command(name="get")
def get_cmd(
    name: str,
    start: Optional[str] = typer.Option(
        None, "--start", help="ISO date lower bound, e.g. 2020-01-01."
    ),
    end: Optional[str] = typer.Option(None, "--end", help="ISO date upper bound."),
    limit: Optional[int] = typer.Option(
        None,
        "--limit",
        "-n",
        help="Max rows. Default: full dataset (Pro) or the 50,000-row Free cap.",
    ),
    fmt: str = typer.Option(
        "csv", "--format", "-f", help="Output format: csv | json | parquet."
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", "-o", help="Write to file. Default: stdout."
    ),
    dimensions: Optional[str] = typer.Option(
        None,
        "--dimensions",
        help="Case-insensitive substring filter on dimension columns, e.g. 'auckland'.",
    ),
    api_key: Optional[str] = typer.Option(None, "--api-key"),
) -> None:
    """Fetch a dataset and write rows to stdout or a file.

    Examples
    --------
        eolas get nz_cpi --format csv > cpi.csv
        eolas get nz_cpi --start 2020-01-01 --format json | jq '.[].value'
        eolas get sa2_2023 --format parquet --out sa2.parquet
        eolas get building_consents --dimensions auckland --format csv
    """
    fmt = fmt.lower()
    if fmt not in ("csv", "json", "parquet"):
        _bail(f"unknown --format {fmt!r}; expected csv | json | parquet", EXIT_USAGE)
    if fmt == "parquet" and out is None:
        _bail(
            "parquet requires --out FILE (binary cannot be safely streamed to stdout)",
            EXIT_USAGE,
        )

    try:
        df = _client(api_key).get(
            name, start=start, end=end, limit=limit, dimensions=dimensions
        )
    except EolasError as e:
        _bail(str(e), _exit_for(e))

    dest = out.expanduser().resolve() if out else None
    if fmt == "csv":
        df.to_csv(dest if dest else sys.stdout, index=False)
    elif fmt == "json":
        text = df.to_json(orient="records", date_format="iso")
        if dest:
            dest.write_text(text + "\n")
        else:
            sys.stdout.write(text)
            sys.stdout.write("\n")
    elif fmt == "parquet":
        df.to_parquet(dest, index=False)

    if dest:
        Console(stderr=True).print(f"[green]Wrote {len(df)} rows →[/green] {dest}")


# ────────────────────────────────────────────────────────────────────────────
# download command — bulk snapshot when available; live API otherwise (OECD/CPI)
# ────────────────────────────────────────────────────────────────────────────

# Map CLI --format aliases to the values the server (and client.download_bulk) accept.
_DOWNLOAD_FORMAT_MAP = {
    "parquet": "parquet",
    "csv": "csv_gz",
    "csv_gz": "csv_gz",
    "geoparquet": "geoparquet",
}

# Live /v1/datasets/{name}/data formats when bulk export is unavailable.
_LIVE_DOWNLOAD_FORMAT_MAP = {
    "parquet": "parquet",
    "csv": "csv",
    "csv_gz": "csv",
    "geoparquet": "parquet",
}

# Default output-file extensions for each format (used when --out is not set).
_DOWNLOAD_EXT = {
    "parquet": ".parquet",
    "csv_gz": ".csv.gz",
    "geoparquet": ".geo.parquet",
}

_LIVE_DOWNLOAD_EXT = {
    "parquet": ".parquet",
    "csv": ".csv",
    "csv_gz": ".csv",
    "geoparquet": ".parquet",
}


@app.command(name="download")
def download_cmd(
    name: str,
    fmt: str = typer.Option(
        "parquet",
        "--format",
        "-f",
        help="Output format: parquet (default) | csv | geoparquet.",
    ),
    freshness: str = typer.Option(
        "auto",
        "--freshness",
        help=(
            "auto (default — server picks based on plan: Pro→current; bulk is "
            "Pro-only, Free keys get 402) | monthly | current"
        ),
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        "-o",
        help=(
            "Where to write the file. Defaults to <name>.<ext> in the current directory. "
            "Binary output — cannot stream to stdout."
        ),
    ),
    no_progress: bool = typer.Option(
        False,
        "--no-progress",
        help="Disable the download progress bar (useful when output is captured by a log collector).",
    ),
    show_progress: bool = typer.Option(
        False,
        "--progress",
        help="Always show the download progress bar (even when stdout/stderr are not a TTY).",
    ),
    api_key: Optional[str] = typer.Option(None, "--api-key"),
) -> None:
    """Download a dataset as a single file (Parquet, CSV, or GeoParquet).

    Uses /v1/bulk when the dataset permits bulk export. OECD and other
    licence-restricted datasets (e.g. nz_cpi) are downloaded via the live
    /v1/datasets/{name}/data endpoint instead.

    Examples
    --------
        eolas download nz_cpi
        eolas download nz_cpi --format csv --out cpi.csv
        eolas download nz_cpi --freshness monthly
        eolas download territorial_authority_2023 --format geoparquet
    """
    fmt_lower = fmt.lower()
    if fmt_lower not in _DOWNLOAD_FORMAT_MAP:
        _bail(
            f"unknown --format {fmt!r}; expected parquet, csv, or geoparquet",
            EXIT_USAGE,
        )
    if freshness not in ("auto", "monthly", "current"):
        _bail(
            f"unknown --freshness {freshness!r}; expected auto, monthly, or current",
            EXIT_USAGE,
        )

    client = _client(api_key)
    use_live = False
    try:
        meta = client.info(name)
        # Only OECD/licence-blocked datasets (bulk_export_class=none) use the
        # live /data path by default. Missing field → bulk (same as download_bulk).
        use_live = (meta.get("bulk_export_class") or "").lower() == "none"
    except EolasError as e:
        _bail(str(e), _exit_for(e))

    if show_progress and no_progress:
        _bail("--progress and --no-progress are mutually exclusive", EXIT_USAGE)
    if show_progress:
        _progress: Optional[bool] = True
    elif no_progress:
        _progress = False
    else:
        _progress = None

    if use_live:
        if freshness != "auto":
            err_console.print(
                "[yellow]note:[/yellow] --freshness is ignored for live API downloads "
                "(bulk snapshots are not available for this dataset)."
            )
        live_fmt = _LIVE_DOWNLOAD_FORMAT_MAP[fmt_lower]
        reported_fmt = live_fmt
        if out is None:
            out = Path.cwd() / f"{name}{_LIVE_DOWNLOAD_EXT[fmt_lower]}"
        else:
            out = out.expanduser().resolve()
        try:
            result_path = client.download(
                name,
                path=out,
                format=live_fmt,
                progress=_progress,
            )
        except EolasError as e:
            _bail(str(e), _exit_for(e))
    else:
        server_fmt = _DOWNLOAD_FORMAT_MAP[fmt_lower]
        reported_fmt = server_fmt
        if out is None:
            ext = _DOWNLOAD_EXT[server_fmt]
            out = Path.cwd() / f"{name}{ext}"
        else:
            out = out.expanduser().resolve()

        try:
            result_path = client.download_bulk(
                name,
                freshness=freshness,
                format=server_fmt,
                path=out,
                progress=_progress,
            )
        except BulkUpgradeRequired as e:
            err_console.print(f"[red]error:[/red] {e}")
            err_console.print("[dim]→ https://eolas.nz/pricing[/dim]")
            raise typer.Exit(code=EXIT_AUTH)
        except BulkLicenceRestricted:
            live_fmt = _LIVE_DOWNLOAD_FORMAT_MAP[fmt_lower]
            reported_fmt = live_fmt
            try:
                result_path = client.download(
                    name,
                    path=out,
                    format=live_fmt,
                    progress=_progress,
                )
            except EolasError as e:
                _bail(str(e), _exit_for(e))
        except BulkNotYetAvailable as e:
            err_console.print(f"[yellow]unavailable:[/yellow] {e}")
            raise typer.Exit(code=EXIT_API)
        except EolasError as e:
            _bail(str(e), _exit_for(e))

    size_bytes = result_path.stat().st_size
    if size_bytes >= 1_048_576:
        size_str = f"{size_bytes / 1_048_576:.1f} MB"
    elif size_bytes >= 1_024:
        size_str = f"{size_bytes / 1_024:.1f} KB"
    else:
        size_str = f"{size_bytes} B"

    if sys.stdout.isatty():
        Console().print(
            f"[green]downloaded[/green] {result_path.name}  " f"[dim]({size_str})[/dim]"
        )
        # Surface the snapshot version if the server sent it (only available
        # when we can introspect the last response, which the current
        # architecture doesn't expose — leave a placeholder for future wiring).
    else:
        sys.stdout.write(
            json.dumps(
                {
                    "path": str(result_path),
                    "bytes": size_bytes,
                    "format": reported_fmt,
                    "freshness": freshness,
                }
            )
        )
        sys.stdout.write("\n")


# ────────────────────────────────────────────────────────────────────────────
# sync command — unified CDC dispatcher (client.sync()):
#   snapshot-tier  → HEAD-check + full re-download when snapshot changes
#   changelog-tier → incremental /changes feed merged into the local file
# ────────────────────────────────────────────────────────────────────────────

# Named duration aliases for --watch.
_WATCH_NAMED: dict[str, int] = {
    "hourly": 3_600,
    "daily": 86_400,
    "weekly": 604_800,
}

# Suffix multipliers for unit-suffixed values (e.g. "30s", "5m", "1h", "1d").
_WATCH_SUFFIXES: dict[str, int] = {
    "s": 1,
    "m": 60,
    "h": 3_600,
    "d": 86_400,
}


def _parse_watch_duration(raw: str) -> int:
    """Parse a ``--watch`` duration string to an integer number of seconds.

    Accepted forms:
    - ``"60"`` or ``"60s"`` — 60 seconds
    - ``"5m"``  — 5 minutes
    - ``"1h"``  — 1 hour
    - ``"1d"``  — 1 day
    - ``"hourly"`` / ``"daily"`` / ``"weekly"`` — named aliases

    Anything not recognised raises ``ValueError``.
    """
    s = raw.strip().lower()

    # Named aliases first.
    if s in _WATCH_NAMED:
        return _WATCH_NAMED[s]

    # Unit-suffixed form: <int><suffix>
    if s and s[-1] in _WATCH_SUFFIXES:
        num_str = s[:-1]
        suffix = s[-1]
        try:
            n = int(num_str)
        except ValueError:
            raise ValueError(
                f"Invalid --watch duration {raw!r}: expected an integer before {suffix!r}."
            )
        if n <= 0:
            raise ValueError(
                f"Invalid --watch duration {raw!r}: value must be positive."
            )
        return n * _WATCH_SUFFIXES[suffix]

    # Plain integer (seconds).
    try:
        n = int(s)
    except ValueError:
        raise ValueError(
            f"Invalid --watch duration {raw!r}. "
            "Expected a number like '60', '30s', '5m', '1h', '1d', "
            "or a named token: hourly, daily, weekly."
        )
    if n <= 0:
        raise ValueError(f"Invalid --watch duration {raw!r}: value must be positive.")
    return n


def _format_bytes(n: int) -> str:
    """Human-readable byte count."""
    if n >= 1_048_576:
        return f"{n / 1_048_576:.1f} MB"
    if n >= 1_024:
        return f"{n / 1_024:.1f} KB"
    return f"{n} B"


def _sync_result_payload(
    result: SyncResult,
    *,
    server_fmt: str,
    freshness: str,
) -> dict:
    """Machine-readable sync result for piped / scripted invocations."""
    payload: dict = {
        "status": result.status,
        "path": str(result.path),
        "bytes_downloaded": result.bytes_downloaded,
        "sync_mode": result.sync_mode or "snapshot",
        "format": server_fmt,
        "freshness": freshness,
        "previous_snapshot_id": result.previous_snapshot_id,
        "current_snapshot_id": result.current_snapshot_id,
    }
    if result.sync_mode == "changelog":
        payload["previous_seq"] = result.previous_seq
        payload["current_seq"] = result.current_seq
        payload["ops_applied"] = result.ops_applied
    return payload


def _sync_status_detail(result: SyncResult) -> str:
    """One-line human summary of a sync result."""
    if result.sync_mode == "changelog":
        seq = result.current_seq
        if result.status == "unchanged":
            return f"unchanged (seq {seq}, 0 ops)"
        if result.status == "downloaded":
            size_str = _format_bytes(result.bytes_downloaded)
            return f"downloaded changelog baseline (seq {seq}, {size_str})"
        ops = result.ops_applied or 0
        if result.bytes_downloaded:
            size_str = _format_bytes(result.bytes_downloaded)
            return f"re-baselined (seq {seq}, {size_str})"
        return f"updated (+{ops} ops, seq {seq})"

    snap_short = (
        result.current_snapshot_id[:8]
        if len(result.current_snapshot_id) > 8
        else result.current_snapshot_id
    )
    if result.status == "unchanged":
        return f"unchanged (snapshot {snap_short}…)"
    size_str = _format_bytes(result.bytes_downloaded)
    verb = "downloaded" if result.status == "downloaded" else "updated to"
    return f"{verb} snapshot {snap_short}… ({size_str})"


def _sync_timestamp() -> str:
    """Current local time in ISO-like format with timezone label."""
    import datetime

    now = datetime.datetime.now().astimezone()
    # tzname() can be None on some platforms; fall back gracefully.
    tz = now.strftime("%Z") or now.strftime("%z")
    return now.strftime(f"%H:%M:%S {tz}")


@app.command(name="sync")
def sync_cmd(
    name: Optional[str] = typer.Argument(
        None,
        help="Dataset name to sync (e.g. nz_cpi). Required.",
    ),
    fmt: str = typer.Option(
        "parquet",
        "--format",
        "-f",
        help="Output format: parquet (default) | csv | geoparquet.",
    ),
    freshness: str = typer.Option(
        "auto",
        "--freshness",
        help="auto (default) | monthly | current.",
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        "-o",
        help="Where to write the file. Defaults to <name>.<ext> in the current directory.",
    ),
    watch: Optional[str] = typer.Option(
        None,
        "--watch",
        help="Poll on a repeating schedule, e.g. '1h', 'daily', '30m'.",
    ),
    no_progress: bool = typer.Option(
        False,
        "--no-progress",
        help="Disable the download progress bar.",
    ),
    api_key: Optional[str] = typer.Option(None, "--api-key"),
) -> None:
    """Keep a local dataset file up to date — routes on the dataset's CDC tier.

    Snapshot-tier datasets (most tables): a HEAD request checks
    X-Snapshot-Version; the file is re-downloaded only when the snapshot
    changes.

    Changelog-tier datasets (high-churn SCD2/append streams): the first call
    downloads a baseline; later calls fetch only new rows from /changes and
    merge them into the local file.

    Examples
    --------
        eolas sync nz_cpi
        eolas sync nz_cpi --format csv --out ~/data/cpi.csv.gz
        eolas sync nz_building_outlines --out ~/data/buildings.parquet
        eolas sync nz_cpi --watch 1h
        eolas sync nz_cpi --watch hourly --out ~/data/cpi.parquet
    """
    if name is None:
        _bail(
            "dataset name is required. Example: eolas sync nz_cpi",
            EXIT_USAGE,
        )

    fmt_lower = fmt.lower()
    if fmt_lower not in _DOWNLOAD_FORMAT_MAP:
        _bail(
            f"unknown --format {fmt!r}; expected parquet, csv, or geoparquet",
            EXIT_USAGE,
        )
    if freshness not in ("auto", "monthly", "current"):
        _bail(
            f"unknown --freshness {freshness!r}; expected auto, monthly, or current",
            EXIT_USAGE,
        )

    server_fmt = _DOWNLOAD_FORMAT_MAP[fmt_lower]
    if out is None:
        ext = _DOWNLOAD_EXT[server_fmt]
        out = Path.cwd() / f"{name}{ext}"
    else:
        out = out.expanduser().resolve()

    # Parse --watch before doing any network work, so bad values fail fast.
    interval_secs: Optional[int] = None
    if watch is not None:
        try:
            interval_secs = _parse_watch_duration(watch)
        except ValueError as e:
            _bail(str(e), EXIT_USAGE)

    sync_client = _client(api_key)

    try:
        tier_meta = sync_client.info(name)
    except EolasError as e:
        _bail(str(e), _exit_for(e))

    tier = tier_meta.get("cdc_serving_tier") or "snapshot"
    if tier == "changelog":
        if server_fmt != "parquet":
            _bail(
                f"{name!r} is changelog-tier CDC — only --format parquet is supported.",
                EXIT_USAGE,
            )
        if freshness != "auto":
            err_console.print(
                "[yellow]note:[/yellow] --freshness is ignored for changelog-tier "
                "datasets (baseline always uses the current snapshot)."
            )

    # In watch mode progress bars are always disabled — each iteration is a
    # scripted background check and a fresh bar per poll would spam the log.
    # In single-shot mode respect --no-progress; default auto-detects isatty().
    if interval_secs is not None or no_progress:
        _progress: Optional[bool] = False
    else:
        _progress = None  # auto-detect

    def _run_once() -> None:
        try:
            result = sync_client.sync(
                name,
                path=out,
                format=server_fmt,
                freshness=freshness,
                progress=_progress,
            )
        except BulkUpgradeRequired as e:
            err_console.print(f"[red]error:[/red] {e}")
            err_console.print("[dim]→ https://eolas.nz/pricing[/dim]")
            raise typer.Exit(code=EXIT_AUTH)
        except ChangesUpgradeRequired as e:
            err_console.print(f"[red]error:[/red] {e}")
            err_console.print("[dim]→ https://eolas.nz/pricing[/dim]")
            raise typer.Exit(code=EXIT_AUTH)
        except BulkLicenceRestricted as e:
            err_console.print(f"[red]error:[/red] {e}")
            err_console.print(
                "[dim]Use `eolas get` to query this dataset via the live API instead.[/dim]"
            )
            raise typer.Exit(code=EXIT_AUTH)
        except ChangesLicenceRestricted as e:
            err_console.print(f"[red]error:[/red] {e}")
            err_console.print(
                "[dim]Use `eolas get` to query this dataset via the live API instead.[/dim]"
            )
            raise typer.Exit(code=EXIT_AUTH)
        except BulkNotYetAvailable as e:
            err_console.print(f"[yellow]unavailable:[/yellow] {e}")
            raise typer.Exit(code=EXIT_API)
        except ValueError as e:
            _bail(str(e), EXIT_USAGE)
        except EolasError as e:
            _bail(str(e), _exit_for(e))

        detail = _sync_status_detail(result)
        if interval_secs is not None:
            ts = _sync_timestamp()
            colour = "dim" if result.status == "unchanged" else "green"
            Console().print(f"[dim][{ts}][/dim] [{colour}]{detail}[/{colour}]")
        elif sys.stdout.isatty():
            Console().print(f"[green]{detail}[/green]  {out.name}")
        else:
            sys.stdout.write(
                json.dumps(
                    _sync_result_payload(
                        result,
                        server_fmt=server_fmt,
                        freshness=freshness,
                    )
                )
            )
            sys.stdout.write("\n")

    if interval_secs is None:
        # Single-shot mode.
        _run_once()
        return

    # Watch loop: run, sleep, repeat. Exit cleanly on Ctrl-C (SIGINT).
    _stop = False

    def _handle_sigint(sig, frame):  # noqa: ARG001
        nonlocal _stop
        _stop = True

    old_handler = signal.signal(signal.SIGINT, _handle_sigint)
    try:
        while not _stop:
            _run_once()
            # Sleep in small slices so Ctrl-C is noticed quickly.
            slept = 0
            while slept < interval_secs and not _stop:
                time.sleep(min(1, interval_secs - slept))
                slept += 1
    except (typer.Exit, SystemExit):
        raise
    finally:
        signal.signal(signal.SIGINT, old_handler)


# ────────────────────────────────────────────────────────────────────────────
# auth subcommands
# ────────────────────────────────────────────────────────────────────────────


def _mask(key: str) -> str:
    if not key:
        return "(none)"
    return key[:8] + "…" if len(key) > 8 else key


def _show_plan_notice(key: str) -> None:
    """One-time plan message after saving a key (trial row cap / end date).

    Best effort: any network or API failure is silent, so saving a key never
    fails because of it. Set EOLAS_NO_NOTICE=1 to skip the lookup.
    """
    if os.environ.get("EOLAS_NO_NOTICE"):
        return
    try:
        import warnings

        from .client import Client

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            info = Client(api_key=key, timeout=(3, 5)).me()
    except Exception:
        return
    notice = info.get("notice")
    if notice:
        typer.echo(f"plan: {info.get('plan')} - {notice}")
    elif info.get("plan"):
        typer.echo(f"plan: {info['plan']}")


@auth_app.command("set-key")
def auth_set_key(
    api_key: str = typer.Option(
        ...,
        "--key",
        prompt="API key",
        hide_input=True,
        help="Your eolas.nz API key. Will be saved to ~/.eolas/config.json (chmod 600).",
    ),
) -> None:
    """Save your API key to ~/.eolas/config.json."""
    CONFIG_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    _write_private_file(CONFIG_FILE, json.dumps({"api_key": api_key}, indent=2) + "\n")
    typer.echo(f"saved {CONFIG_FILE}")
    _show_plan_notice(api_key)


@auth_app.command("save-key")
def auth_save_key(
    key: Optional[str] = typer.Argument(
        None,
        help="API key to save. Omit to be prompted interactively.",
    ),
) -> None:
    """Save your API key to the OS keyring (macOS Keychain / Windows Credential Manager / Linux Secret Service).

    Requires the 'secure' extra: pip install 'eolas-data[secure]'

    The key is stored under service="eolas", username="api-key" — the same
    slot that the R client reads, so a key saved from Python is visible from R
    and vice versa.

    Examples
    --------
        eolas auth save-key
        eolas auth save-key vs_mykey
        echo vs_mykey | eolas auth save-key
    """
    try:
        import keyring as _kr
    except ImportError:
        _bail(
            "OS-keyring support requires the 'secure' extra: "
            "pip install 'eolas-data[secure]'",
            EXIT_USAGE,
        )

    # Key may come from: positional arg, stdin pipe, or interactive prompt.
    if key is None:
        if not sys.stdin.isatty():
            # Piped input — strip trailing newline.
            key = sys.stdin.read().strip()
        else:
            key = typer.prompt("API key", hide_input=True)

    if not key:
        _bail("API key cannot be empty", EXIT_USAGE)

    try:
        _kr.set_password(_KEYRING_SERVICE, _KEYRING_USERNAME, key)
    except Exception as exc:
        _bail(f"keyring write failed: {exc}", EXIT_GENERIC)

    typer.echo(f"saved key {_mask(key)} to OS keyring (service={_KEYRING_SERVICE!r})")
    _show_plan_notice(key)


@auth_app.command("clear-key")
def auth_clear_key() -> None:
    """Remove the API key from the OS keyring.

    Requires the 'secure' extra: pip install 'eolas-data[secure]'
    """
    try:
        import keyring as _kr
    except ImportError:
        _bail(
            "OS-keyring support requires the 'secure' extra: "
            "pip install 'eolas-data[secure]'",
            EXIT_USAGE,
        )

    try:
        _kr.delete_password(_KEYRING_SERVICE, _KEYRING_USERNAME)
        typer.echo("cleared API key from OS keyring")
    except _kr.errors.PasswordDeleteError:
        typer.echo("no API key found in OS keyring (nothing to clear)")
    except Exception as exc:
        _bail(f"keyring delete failed: {exc}", EXIT_GENERIC)


@auth_app.command("status")
def auth_status() -> None:
    """Show the resolved API key (masked) and which source supplied it.

    Checks all sources in precedence order:
    1. EOLAS_API_KEY environment variable
    2. OS keyring (if 'secure' extra installed)
    3. ~/.eolas/config.json (config file)
    """
    v = os.getenv("EOLAS_API_KEY")
    if v:
        typer.echo(f"key:    {_mask(v)}\nsource: env EOLAS_API_KEY")
        return
    kr = _keyring_get()
    if kr:
        typer.echo(
            f"key:    {_mask(kr)}\nsource: OS keyring (service={_KEYRING_SERVICE!r})"
        )
        return
    if CONFIG_FILE.exists():
        try:
            k = json.loads(CONFIG_FILE.read_text()).get("api_key", "")
        except (json.JSONDecodeError, OSError) as e:
            _bail(f"could not read {CONFIG_FILE}: {e}")
        typer.echo(f"key:    {_mask(k)}\nsource: {CONFIG_FILE}")
        return
    typer.echo(
        "no API key configured\n"
        "options:\n"
        "  eolas auth save-key           # OS keyring (recommended for workstations)\n"
        "  eolas auth set-key            # config file\n"
        "  export EOLAS_API_KEY=vs_...   # environment variable"
    )


@auth_app.command("clear")
def auth_clear() -> None:
    """Remove ~/.eolas/config.json (does not unset env vars or clear keyring)."""
    if CONFIG_FILE.exists():
        CONFIG_FILE.unlink()
        typer.echo(f"removed {CONFIG_FILE}")
    else:
        typer.echo(f"no config at {CONFIG_FILE}")


# ────────────────────────────────────────────────────────────────────────────
# schedule subcommands — cron (POSIX) / Task Scheduler (Windows)
# ────────────────────────────────────────────────────────────────────────────


def _resolve_eolas_path() -> str:
    """Find the absolute path to the `eolas` binary, for use inside cron lines.
    cron runs with a minimal PATH so we can't rely on `eolas` resolving."""
    import shutil as _shutil

    p = _shutil.which("eolas")
    if not p:
        # Fallback: invoke the python module directly (works even if the script
        # entry point isn't on PATH, e.g. inside an unusual venv layout).
        return f"{sys.executable} -m eolas_data.cli"
    return p


def _config_or_env_set() -> bool:
    """True if at least one source of API key resolution has a value."""
    return bool(_load_api_key())


@schedule_app.command("add")
def schedule_add(
    name: str,
    out: Path = typer.Option(
        ...,
        "--out",
        "-o",
        help="Where to write the fetched data on each run. REQUIRED — cron jobs have no terminal.",
    ),
    interval: Optional[str] = typer.Option(
        None, "--interval", help="hourly | daily | weekly | monthly. Default: daily."
    ),
    cron: Optional[str] = typer.Option(
        None,
        "--cron",
        help="Custom cron expression, e.g. '0 6 * * 1'. POSIX only. Mutually exclusive with --interval.",
    ),
    fmt: str = typer.Option("csv", "--format", "-f", help="csv | json | parquet."),
    start: Optional[str] = typer.Option(None, "--start"),
    end: Optional[str] = typer.Option(None, "--end"),
    daily: bool = typer.Option(False, "--daily", help="Shortcut for --interval daily."),
    weekly: bool = typer.Option(
        False, "--weekly", help="Shortcut for --interval weekly."
    ),
    hourly: bool = typer.Option(
        False, "--hourly", help="Shortcut for --interval hourly."
    ),
    monthly: bool = typer.Option(
        False, "--monthly", help="Shortcut for --interval monthly."
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print what would be installed; don't touch crontab/Task Scheduler.",
    ),
) -> None:
    """Schedule a recurring fetch. Defaults to daily at 06:00 local time.

    The job will run as your user, with the env var search path cron provides
    by default. Make sure your API key is in ~/.eolas/config.json (run `eolas
    auth set-key` first) so the scheduled run can authenticate.
    """
    # ----- pre-flight checks ----------------------------------------------
    if not _config_or_env_set():
        _bail(
            "no API key configured. Run `eolas auth set-key` first so the "
            "scheduled job can authenticate.",
            EXIT_USAGE,
        )

    # ----- collapse interval flags ----------------------------------------
    flag_count = sum(
        [daily, weekly, hourly, monthly, interval is not None, cron is not None]
    )
    if flag_count > 1:
        _bail(
            "only one of --hourly/--daily/--weekly/--monthly/--interval/--cron may be set",
            EXIT_USAGE,
        )
    chosen_interval: Optional[str] = None
    if hourly:
        chosen_interval = "hourly"
    elif daily:
        chosen_interval = "daily"
    elif weekly:
        chosen_interval = "weekly"
    elif monthly:
        chosen_interval = "monthly"
    elif interval:
        chosen_interval = interval
    if cron and chosen_interval:
        _bail("--cron and an interval flag are mutually exclusive", EXIT_USAGE)
    if not cron and not chosen_interval:
        chosen_interval = "daily"  # default

    # ----- bulk-sync guard (OECD / licence-blocked datasets) ----------------
    if not start and not end:
        try:
            meta = _client().info(name)
            if (meta.get("bulk_export_class") or "").lower() == "none":
                _bail(
                    f"{name!r} cannot be bulk-synced (bulk_export_class=none — "
                    "typically OECD/licence-restricted). Use "
                    f"`eolas get {name} --out {out}` in cron instead, or pass "
                    "--start/--end for a date-bounded get job.",
                    EXIT_USAGE,
                )
        except EolasError:
            pass  # let schedule install fail later if info lookup fails

    # ----- build the command line -----------------------------------------
    out_path = out.expanduser().resolve()
    eolas_bin = _resolve_eolas_path()
    command = _schedule.build_command(
        eolas_bin, name, str(out_path), start=start, end=end, fmt=fmt
    )

    # ----- platform-specific schedule expression --------------------------
    if _schedule.is_windows():
        if cron:
            _bail(
                "custom --cron expressions aren't supported on Windows; use --interval instead",
                EXIT_USAGE,
            )
        schedule_expr = chosen_interval
    else:
        if cron:
            try:
                _schedule.validate_cron_expr(cron)
            except ValueError as e:
                _bail(str(e), EXIT_USAGE)
            schedule_expr = cron
        else:
            schedule_expr = _schedule.interval_to_cron(chosen_interval)

    # ----- dry run --------------------------------------------------------
    if dry_run:
        if _schedule.is_windows():
            typer.echo(
                f"[dry-run] would create scheduled task {_schedule.TASK_PREFIX}{name}"
            )
            typer.echo(f"          run: {command}")
            typer.echo(f"          schedule: {schedule_expr}")
        else:
            typer.echo(f"[dry-run] would append to crontab:")
            typer.echo(f"  {schedule_expr} {command}  {_schedule.SENTINEL} {name}")
        return

    # ----- install --------------------------------------------------------
    try:
        _schedule.add(name, schedule_expr, command)
    except (RuntimeError, ValueError) as e:
        _bail(str(e), EXIT_GENERIC)

    typer.echo(f"scheduled '{name}' → {out_path}")
    typer.echo(f"  schedule: {schedule_expr}")
    typer.echo(f"  remove with: eolas schedule remove {name}")


@schedule_app.command("list")
def schedule_list(
    json_out: bool = _json_option(),
    ndjson_out: bool = _ndjson_option(),
) -> None:
    """List all eolas-managed scheduled tasks."""
    mode = _output_mode(json_out, ndjson_out)
    try:
        entries = _schedule.list_entries()
    except RuntimeError as e:
        _bail(str(e), EXIT_GENERIC)

    if mode is not None:
        _emit_records(
            (
                {"name": e.name, "schedule": e.schedule, "command": e.command}
                for e in entries
            ),
            mode,
        )
        return

    if not entries:
        typer.echo("no eolas schedules installed")
        return

    table = Table(title=f"{len(entries)} schedule{'' if len(entries) == 1 else 's'}")
    table.add_column("name", style="cyan", no_wrap=True)
    table.add_column("schedule", style="magenta", no_wrap=True)
    table.add_column("command")
    for e in entries:
        table.add_row(e.name, e.schedule, e.command)
    Console().print(table)


@schedule_app.command("remove")
def schedule_remove(name: str) -> None:
    """Remove a scheduled task by name."""
    try:
        removed = _schedule.remove(name)
    except RuntimeError as e:
        _bail(str(e), EXIT_GENERIC)
    if removed:
        typer.echo(f"removed schedule '{name}'")
    else:
        typer.echo(f"no schedule named '{name}' found")
        raise typer.Exit(code=EXIT_NOT_FOUND)


# ────────────────────────────────────────────────────────────────────────────
# integrate subcommands — Enterprise plan only, generates connector configs
# ────────────────────────────────────────────────────────────────────────────


def _run_integration(
    platform: str,
    datasets: str,
    output: Path,
    force: bool,
    api_key: Optional[str],
    json_out: bool,
    ndjson_out: bool,
) -> None:
    """Shared implementation for all `eolas integrate <platform>` commands.

    ``--json`` and ``--ndjson`` both print one summary object (not a list).
    """
    mode = _output_mode(json_out, ndjson_out)
    ds_list = [d.strip() for d in datasets.split(",") if d.strip()]
    if not ds_list:
        _bail("--datasets cannot be empty", EXIT_USAGE)

    try:
        files = _client(api_key).integration(platform, ds_list)
    except AuthenticationError as e:
        # Server's 403 detail flows through — usually the "Enterprise feature"
        # upgrade message. We surface it verbatim plus a pricing link.
        err_console.print(f"[red]error:[/red] {e}")
        err_console.print("[dim]→ https://eolas.nz/pricing[/dim]")
        raise typer.Exit(code=EXIT_AUTH)
    except EolasError as e:
        _bail(str(e), _exit_for(e))

    if not files:
        _bail(f"server returned no files for platform {platform!r}", EXIT_API)

    # Default output dir is per-platform so two integrations don't clobber each
    # other in the user's cwd.
    out_dir = output.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    skipped: list[Path] = []
    for filename, content in files.items():
        target = out_dir / filename
        if target.exists() and not force:
            skipped.append(target)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        written.append(target)

    if mode is not None:
        _dump_json(
            {
                "platform": platform,
                "output_dir": str(out_dir),
                "written": [str(p) for p in written],
                "skipped": [str(p) for p in skipped],
            }
        )
        return

    Console().print(f"[green]✓[/green] wrote {len(written)} file(s) to {out_dir}")
    for p in written:
        Console().print(f"  [dim]·[/dim] {p.name}")
    if skipped:
        Console().print(
            f"[yellow]skipped {len(skipped)} existing file(s)[/yellow] "
            "(use --force to overwrite):"
        )
        for p in skipped:
            Console().print(f"  [dim]·[/dim] {p.name}")
    # Helpful nudge — every generator drops a README.
    if any(p.name.lower() == "readme.md" for p in written):
        Console().print(f"\nnext: open {out_dir / 'README.md'}")


def _default_output_dir(platform: str) -> Path:
    return Path.cwd() / f"eolas-{platform}"


@integrate_app.command("meltano")
def integrate_meltano(
    datasets: str = typer.Option(
        ...,
        "--datasets",
        "-d",
        help="Comma-separated dataset names, e.g. 'nz_cpi,nz_gdp'.",
    ),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Output directory. Default: ./eolas-meltano/"
    ),
    force: bool = typer.Option(
        False, "--force", "-f", help="Overwrite existing files in the output directory."
    ),
    json_out: bool = _json_option(),
    ndjson_out: bool = _ndjson_option(),
    api_key: Optional[str] = typer.Option(None, "--api-key"),
) -> None:
    """[verified] Generate a Meltano project (uses `tap-rest-api-msdk`) for the chosen datasets."""
    _run_integration(
        "meltano",
        datasets,
        output or _default_output_dir("meltano"),
        force,
        api_key,
        json_out,
        ndjson_out,
    )


@integrate_app.command("fivetran")
def integrate_fivetran(
    datasets: str = typer.Option(..., "--datasets", "-d"),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Default: ./eolas-fivetran/"
    ),
    force: bool = typer.Option(False, "--force", "-f"),
    json_out: bool = _json_option(),
    ndjson_out: bool = _ndjson_option(),
    api_key: Optional[str] = typer.Option(None, "--api-key"),
) -> None:
    """[experimental] Generate a Fivetran Connector Builder YAML for the chosen datasets.

    Output is structure-verified (parses as YAML, has all the fields the spec
    documents) but has not yet been end-to-end tested against a real Fivetran
    Connector Builder import. If the import rejects with a schema error,
    please share the error so the generator can be fixed.
    """
    _run_integration(
        "fivetran",
        datasets,
        output or _default_output_dir("fivetran"),
        force,
        api_key,
        json_out,
        ndjson_out,
    )
    if not json_out and not ndjson_out:
        err_console.print(
            "[yellow]experimental:[/yellow] Fivetran output is structure-verified "
            "but not yet end-to-end tested against a real account."
        )


@integrate_app.command("azure-data-factory")
def integrate_adf(
    datasets: str = typer.Option(..., "--datasets", "-d"),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Default: ./eolas-adf/"
    ),
    force: bool = typer.Option(False, "--force", "-f"),
    json_out: bool = _json_option(),
    ndjson_out: bool = _ndjson_option(),
    api_key: Optional[str] = typer.Option(None, "--api-key"),
) -> None:
    """[experimental] Generate Azure Data Factory linked-service / dataset / pipeline JSON.

    Output is structure-verified (linked-service references resolve, datasets
    reference real linked services, pipeline activities reference real
    datasets) but has not yet been end-to-end tested against a real Azure
    subscription.
    """
    _run_integration(
        "azure-data-factory",
        datasets,
        output or _default_output_dir("adf"),
        force,
        api_key,
        json_out,
        ndjson_out,
    )
    if not json_out and not ndjson_out:
        err_console.print(
            "[yellow]experimental:[/yellow] Azure Data Factory output is "
            "structure-verified but not yet end-to-end tested against a real subscription."
        )


# ────────────────────────────────────────────────────────────────────────────
# library subcommands — manage the persistent data-file directory
# ────────────────────────────────────────────────────────────────────────────


@library_app.command("set")
def library_set_cmd(
    path: Optional[str] = typer.Argument(
        None,
        help=(
            "Directory to use as the eolas library. "
            "Omit to be prompted interactively."
        ),
    ),
) -> None:
    """Set the library directory where eolas data files are cached.

    The path is written to ~/.eolas/config.json as 'library_dir' and used
    by sync_bulk() / download_bulk() to cache data files on all future calls.
    This takes precedence over the ~/.cache/eolas/ fallback and is also read
    by the R eolas client (same config file).

    Examples
    --------
        eolas library set ~/eolas-library
        eolas library set /data/eolas
        eolas library set          # interactive prompt
    """
    if path is None:
        if not sys.stdin.isatty():
            _bail(
                "no path provided and stdin is not a terminal. "
                "Pass the path as an argument: eolas library set /path/to/lib",
                EXIT_USAGE,
            )
        path = typer.prompt("Library directory path")

    if not path:
        _bail("path cannot be empty", EXIT_USAGE)

    try:
        resolved = library_set(path)
    except Exception as e:
        _bail(f"failed to write config: {e}", EXIT_GENERIC)

    typer.echo(f"library_dir set to {resolved}")
    typer.echo(f"  config file: {Path.home() / '.eolas' / 'config.json'}")


@library_app.command("status")
def library_status_cmd() -> None:
    """Show the current library directory and which source supplies it.

    Checks all sources in precedence order:
    1. EOLAS_LIBRARY environment variable
    2. library_dir in ~/.eolas/config.json
    3. ~/.cache/eolas/ (transient fallback)
    """
    info = library_status()
    source_labels = {
        "env": "env EOLAS_LIBRARY",
        "config": str(Path.home() / ".eolas" / "config.json"),
        "fallback": "fallback (transient — configure a library for reproducibility)",
    }
    label = source_labels.get(info["source"], info["source"])
    typer.echo(f"library: {info['path']}\nsource:  {label}")
    if info["source"] == "fallback":
        typer.echo(
            "\nTo set a persistent library:\n"
            "  eolas library set ~/eolas-library\n"
            "  export EOLAS_LIBRARY=/path/to/lib"
        )


@library_app.command("clear")
def library_clear_cmd() -> None:
    """Remove library_dir from ~/.eolas/config.json.

    After clearing, sync_bulk()/download_bulk() fall back to ~/.cache/eolas/
    (or the EOLAS_LIBRARY env var if set).
    """
    try:
        library_clear()
    except Exception as e:
        _bail(f"failed to update config: {e}", EXIT_GENERIC)
    typer.echo(f"library_dir removed from {Path.home() / '.eolas' / 'config.json'}")


# Allow `python -m eolas_data.cli`
if __name__ == "__main__":
    app()
