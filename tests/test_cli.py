"""Tests for the eolas CLI.

Strategy: spin up the Typer app via Typer's CliRunner, mock HTTP with `responses`.
Avoids touching the real config file by patching CONFIG_FILE / CONFIG_DIR onto a
tmp_path for the auth tests.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import stat
from pathlib import Path

import pytest
import responses as resp_lib
from typer.testing import CliRunner

from eolas_data import cli as cli_module
from eolas_data.cli import app

runner = CliRunner()
BASE = "https://api.eolas.nz"

# Rich bolds each dash separately when color is on (GitHub Actions), so the
# bytes of "--ndjson" are not contiguous until the ANSI codes are removed.
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text: str) -> str:
    return " ".join(_ANSI.sub("", text).split())

DATASET_LIST = [
    {"name": "nz_cpi",  "title": "NZ Consumer Price Index",  "source": "Stats NZ"},
    {"name": "nz_gdp",  "title": "NZ Gross Domestic Product","source": "OECD"},
    {"name": "nz_rbnz", "title": "RBNZ data",                "source": "RBNZ"},
]

RECORDS = [
    {"date": "2023-01-01", "period": "2023Q1", "value": 100.0},
    {"date": "2023-04-01", "period": "2023Q2", "value": 101.5},
]


@pytest.fixture(autouse=True)
def _isolated_config(tmp_path, monkeypatch):
    """Redirect ~/.eolas to a tmp dir so tests don't touch real config."""
    cfg_dir  = tmp_path / ".eolas"
    cfg_file = cfg_dir / "config.json"
    monkeypatch.setattr(cli_module, "CONFIG_DIR",  cfg_dir)
    monkeypatch.setattr(cli_module, "CONFIG_FILE", cfg_file)
    # Also unset any real env-var keys so tests start clean.
    monkeypatch.delenv("EOLAS_API_KEY", raising=False)
    monkeypatch.delenv("VS_API_KEY",    raising=False)
    # Stub the OS-keyring lookup to "no key" so these CLI tests are hermetic —
    # a dev box with a real `eolas` Secret Service entry must not leak into the
    # "no key configured" baseline. Patch cli_module's binding (cli.py does
    # `from .client import _keyring_get`, so it's bound here, not on client).
    # Keyring PRECEDENCE/source behaviour is covered separately in test_keyring.py
    # (which patches keyring.get_password directly and keeps the real _keyring_get).
    monkeypatch.setattr(cli_module, "_keyring_get", lambda: "")
    yield


# ────────────────────────────────────────────────────────────────────────────
# version + health
# ────────────────────────────────────────────────────────────────────────────

def test_version_prints_semver():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip().count(".") == 2  # x.y.z


@resp_lib.activate
def test_health_ok():
    resp_lib.add(resp_lib.GET, f"{BASE}/health", json={"status": "ok"}, status=200)
    result = runner.invoke(app, ["health"])
    assert result.exit_code == 0
    # Output should mention "ok" in either tty or pipe mode
    assert "ok" in result.stdout.lower()


@resp_lib.activate
def test_health_failure_exits_nonzero():
    resp_lib.add(resp_lib.GET, f"{BASE}/health", status=500)
    result = runner.invoke(app, ["health"])
    assert result.exit_code != 0


# ────────────────────────────────────────────────────────────────────────────
# datasets list
# ────────────────────────────────────────────────────────────────────────────

@resp_lib.activate
def test_datasets_list_table_mode():
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/datasets",
                 json={"datasets": DATASET_LIST}, status=200)
    result = runner.invoke(app, ["datasets", "list", "--api-key", "k"])
    assert result.exit_code == 0
    # Even though CliRunner makes stdout non-tty, we should at least see names
    for d in DATASET_LIST:
        assert d["name"] in result.stdout


@resp_lib.activate
def test_datasets_list_json_mode_emits_array():
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/datasets",
                 json={"datasets": DATASET_LIST}, status=200)
    result = runner.invoke(app, ["datasets", "list", "--json", "--api-key", "k"])
    assert result.exit_code == 0
    parsed = json.loads(result.stdout)
    assert isinstance(parsed, list)
    assert len(parsed) == len(DATASET_LIST)
    assert {d["name"] for d in parsed} == {d["name"] for d in DATASET_LIST}


@pytest.mark.parametrize("flag", ["--ndjson", "--jsonl"])
@resp_lib.activate
def test_datasets_list_ndjson_mode_emits_lines(flag):
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/datasets",
                 json={"datasets": DATASET_LIST}, status=200)
    result = runner.invoke(app, ["datasets", "list", flag, "--api-key", "k"])
    assert result.exit_code == 0
    lines = [l for l in result.stdout.splitlines() if l.strip()]
    assert len(lines) == len(DATASET_LIST)
    parsed = [json.loads(l) for l in lines]
    assert {d["name"] for d in parsed} == {d["name"] for d in DATASET_LIST}


def test_datasets_list_json_and_ndjson_are_mutually_exclusive():
    result = runner.invoke(
        app, ["datasets", "list", "--json", "--ndjson", "--api-key", "k"]
    )
    assert result.exit_code == cli_module.EXIT_USAGE
    assert "mutually exclusive" in result.stderr


def test_datasets_list_json_row_with_array_list_empty_and_nan(monkeypatch):
    """Regression: pd.isna() on a list or ndarray is an array, and using it
    as a boolean raises 'the truth value of an empty array is ambiguous'."""
    import numpy as np
    import pandas as pd

    df = pd.DataFrame({
        "name": ["nz_demo"],
        "source": ["Stats NZ"],
        "title": ["Demo"],
        "labels": [["north", "south"]],
        "codes": [np.array([1, 2, 3])],
        "empty": [np.array([])],
        "empty_list": [[]],
        "score": [np.nan],
    })

    class _Stub:
        def list(self, source=None):
            return df

    monkeypatch.setattr(cli_module, "_client", lambda api_key=None: _Stub())
    result = runner.invoke(app, ["datasets", "list", "--json", "--api-key", "k"])
    assert result.exit_code == 0, result.output
    parsed = json.loads(result.stdout)
    assert parsed == [{
        "name": "nz_demo",
        "source": "Stats NZ",
        "title": "Demo",
        "labels": ["north", "south"],
        "codes": [1, 2, 3],
        "empty": [],
        "empty_list": [],
        "score": None,
    }]


def test_help_omits_stale_dataset_count_and_documents_json():
    root = runner.invoke(app, ["--help"])
    assert root.exit_code == 0
    root_text = _plain(root.stdout)
    assert "1,400" not in root_text
    assert "1400" not in root_text
    listed = runner.invoke(app, ["datasets", "list", "--help"])
    assert listed.exit_code == 0
    listed_text = _plain(listed.stdout)
    assert "JSON array" in listed_text
    assert "--ndjson" in listed_text
    assert "--jsonl" in listed_text
    assert "newline-delimited" in listed_text
    assert "Force NDJSON" not in listed_text
    preview = runner.invoke(app, ["datasets", "preview", "--help"])
    schedule = runner.invoke(app, ["schedule", "list", "--help"])
    info = runner.invoke(app, ["datasets", "info", "--help"])
    for result in (preview, schedule, info):
        assert result.exit_code == 0
        text = _plain(result.stdout)
        assert "--json" in text
        assert "--ndjson" in text


@resp_lib.activate
def test_datasets_list_filters_by_source():
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/datasets",
                 json={"datasets": DATASET_LIST}, status=200)
    result = runner.invoke(app, ["datasets", "list", "--source", "Stats NZ",
                                 "--json", "--api-key", "k"])
    assert result.exit_code == 0
    items = json.loads(result.stdout)
    assert len(items) == 1
    assert items[0]["source"] == "Stats NZ"


@resp_lib.activate
def test_datasets_list_search_substring():
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/datasets",
                 json={"datasets": DATASET_LIST}, status=200)
    result = runner.invoke(app, ["datasets", "list", "--search", "consumer",
                                 "--json", "--api-key", "k"])
    assert result.exit_code == 0
    items = json.loads(result.stdout)
    assert {i["name"] for i in items} == {"nz_cpi"}


# ────────────────────────────────────────────────────────────────────────────
# datasets info
# ────────────────────────────────────────────────────────────────────────────

@resp_lib.activate
def test_datasets_info_json():
    meta = {"name": "nz_cpi", "title": "NZ CPI", "source": "Stats NZ", "n_rows": 1234}
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/datasets/nz_cpi", json=meta, status=200)
    result = runner.invoke(app, ["datasets", "info", "nz_cpi", "--json", "--api-key", "k"])
    assert result.exit_code == 0
    parsed = json.loads(result.stdout)
    assert isinstance(parsed, dict)
    assert parsed["name"] == "nz_cpi"


@resp_lib.activate
def test_datasets_info_ndjson_is_one_object():
    """A single record is one JSON object for both --json and --ndjson."""
    meta = {"name": "nz_cpi", "title": "NZ CPI", "source": "Stats NZ"}
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/datasets/nz_cpi", json=meta, status=200)
    result = runner.invoke(app, ["datasets", "info", "nz_cpi", "--ndjson", "--api-key", "k"])
    assert result.exit_code == 0
    parsed = json.loads(result.stdout)
    assert parsed == meta


@resp_lib.activate
def test_datasets_info_not_found_returns_distinct_exit():
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/datasets/missing",
                 json={"detail": "no such dataset"}, status=404)
    result = runner.invoke(app, ["datasets", "info", "missing", "--api-key", "k"])
    assert result.exit_code == cli_module.EXIT_NOT_FOUND


@resp_lib.activate
def test_auth_error_returns_distinct_exit():
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/datasets",
                 json={"detail": "bad key"}, status=401)
    result = runner.invoke(app, ["datasets", "list", "--api-key", "wrong"])
    assert result.exit_code == cli_module.EXIT_AUTH


@resp_lib.activate
def test_rate_limit_returns_distinct_exit():
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/datasets",
                 json={"detail": "limit reached"}, status=429)
    result = runner.invoke(app, ["datasets", "list", "--api-key", "k"])
    assert result.exit_code == cli_module.EXIT_RATE_LIMIT


# ────────────────────────────────────────────────────────────────────────────
# datasets preview
# ────────────────────────────────────────────────────────────────────────────

@resp_lib.activate
def test_datasets_preview_json_is_array():
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/datasets/nz_cpi/preview",
                 json={"rows": RECORDS}, status=200)
    result = runner.invoke(
        app, ["datasets", "preview", "nz_cpi", "--json", "--api-key", "k"]
    )
    assert result.exit_code == 0
    parsed = json.loads(result.stdout)
    assert isinstance(parsed, list)
    assert len(parsed) == len(RECORDS)
    assert parsed[0]["value"] == 100.0


@resp_lib.activate
def test_datasets_preview_ndjson_is_lines():
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/datasets/nz_cpi/preview",
                 json={"rows": RECORDS}, status=200)
    result = runner.invoke(
        app, ["datasets", "preview", "nz_cpi", "--ndjson", "--api-key", "k"]
    )
    assert result.exit_code == 0
    lines = [l for l in result.stdout.splitlines() if l.strip()]
    assert len(lines) == len(RECORDS)
    assert json.loads(lines[0])["period"] == "2023Q1"


# ────────────────────────────────────────────────────────────────────────────
# get
# ────────────────────────────────────────────────────────────────────────────

@resp_lib.activate
def test_get_csv_to_stdout():
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/datasets/nz_cpi/data",
                 json={"data": RECORDS}, status=200)
    result = runner.invoke(app, ["get", "nz_cpi", "--api-key", "k"])
    assert result.exit_code == 0
    # CSV output: header + 2 data rows + possibly trailing newline
    rows = [r for r in result.stdout.splitlines() if r.strip()]
    assert rows[0].split(",")[0] == "date"
    assert len(rows) == 1 + len(RECORDS)


@resp_lib.activate
def test_get_json_format():
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/datasets/nz_cpi/data",
                 json={"data": RECORDS}, status=200)
    result = runner.invoke(app, ["get", "nz_cpi", "--format", "json", "--api-key", "k"])
    assert result.exit_code == 0
    parsed = json.loads(result.stdout.strip().splitlines()[0])
    assert isinstance(parsed, list)
    assert len(parsed) == len(RECORDS)


def test_get_parquet_without_out_fails_with_usage_exit():
    result = runner.invoke(app, ["get", "nz_cpi", "--format", "parquet", "--api-key", "k"])
    assert result.exit_code == cli_module.EXIT_USAGE


def test_get_unknown_format_fails_with_usage_exit():
    result = runner.invoke(app, ["get", "nz_cpi", "--format", "xml", "--api-key", "k"])
    assert result.exit_code == cli_module.EXIT_USAGE


@resp_lib.activate
def test_get_out_prints_success_message(tmp_path):
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/datasets/nz_cpi/data",
                 json={"data": RECORDS}, status=200)
    out = tmp_path / "cpi.csv"
    result = runner.invoke(app, ["get", "nz_cpi", "--out", str(out), "--api-key", "k"])
    assert result.exit_code == 0
    assert out.exists()
    assert "Wrote" in result.stderr and "rows" in result.stderr
    assert str(out) in result.stderr


# ────────────────────────────────────────────────────────────────────────────
# auth
# ────────────────────────────────────────────────────────────────────────────

def test_auth_status_no_config():
    result = runner.invoke(app, ["auth", "status"])
    assert result.exit_code == 0
    assert "no API key" in result.stdout


def test_auth_set_key_writes_config(monkeypatch):
    cfg_file = cli_module.CONFIG_FILE
    result = runner.invoke(app, ["auth", "set-key", "--key", "secrettoken123"])
    assert result.exit_code == 0
    assert cfg_file.exists()
    data = json.loads(cfg_file.read_text())
    assert data["api_key"] == "secrettoken123"
    # File should be 0600 (only owner can read/write)
    mode = oct(cfg_file.stat().st_mode)[-3:]
    assert mode == "600"


def test_auth_status_reads_config_after_set():
    runner.invoke(app, ["auth", "set-key", "--key", "verysecrettoken"])
    result = runner.invoke(app, ["auth", "status"])
    assert result.exit_code == 0
    assert "verysecr" in result.stdout
    assert str(cli_module.CONFIG_FILE) in result.stdout


def test_auth_status_env_var_wins(monkeypatch):
    runner.invoke(app, ["auth", "set-key", "--key", "from_config"])
    monkeypatch.setenv("EOLAS_API_KEY", "from_env_var")
    result = runner.invoke(app, ["auth", "status"])
    assert result.exit_code == 0
    assert "env" in result.stdout
    assert "from_env" in result.stdout


def test_auth_clear_removes_config():
    runner.invoke(app, ["auth", "set-key", "--key", "willbecleared"])
    assert cli_module.CONFIG_FILE.exists()
    result = runner.invoke(app, ["auth", "clear"])
    assert result.exit_code == 0
    assert not cli_module.CONFIG_FILE.exists()


# ────────────────────────────────────────────────────────────────────────────
# schedule
# ────────────────────────────────────────────────────────────────────────────

def _set_up_key():
    """Helper: install a fake API key so schedule add's pre-flight passes."""
    runner.invoke(app, ["auth", "set-key", "--key", "fakekey"])


def _mock_bulk_ok_client(monkeypatch):
    class _MetaClient:
        def info(self, name):
            return {"name": name, "bulk_export_class": "parquet"}

    monkeypatch.setattr(cli_module, "_client", lambda api_key=None: _MetaClient())


def test_schedule_add_rejects_non_bulk_dataset(monkeypatch):
    _set_up_key()

    class _MetaClient:
        def info(self, name):
            return {"name": name, "bulk_export_class": "none"}

    monkeypatch.setattr(cli_module, "_client", lambda api_key=None: _MetaClient())
    result = runner.invoke(app, ["schedule", "add", "nz_cpi",
                                 "--out", "/tmp/x.csv", "--dry-run"])
    assert result.exit_code == cli_module.EXIT_USAGE
    assert "bulk-synced" in result.stderr


def test_schedule_add_requires_api_key():
    # No key configured → pre-flight fails with EXIT_USAGE.
    result = runner.invoke(app, ["schedule", "add", "nz_cpi", "--out", "/tmp/x.csv"])
    assert result.exit_code == cli_module.EXIT_USAGE
    assert "no API key" in result.stderr


def test_schedule_add_dry_run_prints_without_calling_backend(tmp_path, monkeypatch):
    _set_up_key()
    _mock_bulk_ok_client(monkeypatch)
    out_file = tmp_path / "cpi.csv"
    result = runner.invoke(app, ["schedule", "add", "nz_cpi",
                                 "--out", str(out_file), "--dry-run"])
    assert result.exit_code == 0
    assert "dry-run" in result.stdout
    assert "nz_cpi" in result.stdout
    # daily default → 06:00 cron
    assert "0 6 * * *" in result.stdout or "DAILY" in result.stdout


def test_schedule_add_mutually_exclusive_intervals_rejected(monkeypatch):
    _set_up_key()
    _mock_bulk_ok_client(monkeypatch)
    result = runner.invoke(app, ["schedule", "add", "nz_cpi",
                                 "--out", "/tmp/x.csv",
                                 "--daily", "--weekly", "--dry-run"])
    assert result.exit_code == cli_module.EXIT_USAGE
    assert "only one of" in result.stderr


def test_schedule_add_cron_with_interval_rejected(monkeypatch):
    _set_up_key()
    _mock_bulk_ok_client(monkeypatch)
    result = runner.invoke(app, ["schedule", "add", "nz_cpi",
                                 "--out", "/tmp/x.csv",
                                 "--cron", "0 6 * * *", "--daily", "--dry-run"])
    assert result.exit_code == cli_module.EXIT_USAGE


def test_schedule_add_invalid_cron_rejected(monkeypatch):
    _set_up_key()
    _mock_bulk_ok_client(monkeypatch)
    # Force POSIX path so --cron is accepted at all
    monkeypatch.setattr("eolas_data.schedule.is_windows", lambda: False)
    result = runner.invoke(app, ["schedule", "add", "nz_cpi",
                                 "--out", "/tmp/x.csv",
                                 "--cron", "every monday", "--dry-run"])
    assert result.exit_code == cli_module.EXIT_USAGE
    assert "invalid cron" in result.stderr


def test_schedule_remove_not_found_returns_distinct_exit(monkeypatch):
    monkeypatch.setattr("eolas_data.schedule.remove", lambda name: False)
    result = runner.invoke(app, ["schedule", "remove", "nz_cpi"])
    assert result.exit_code == cli_module.EXIT_NOT_FOUND


def test_schedule_list_empty_human_mode(monkeypatch):
    """Without --json, an empty list shows a friendly message."""
    monkeypatch.setattr("eolas_data.schedule.list_entries", lambda: [])
    result = runner.invoke(app, ["schedule", "list"])
    assert result.exit_code == 0
    assert "no eolas schedules" in result.output


def test_schedule_list_empty_json_emits_empty_array(monkeypatch):
    monkeypatch.setattr("eolas_data.schedule.list_entries", lambda: [])
    result = runner.invoke(app, ["schedule", "list", "--json"])
    assert result.exit_code == 0
    assert json.loads(result.stdout) == []


def test_schedule_list_empty_ndjson_emits_nothing(monkeypatch):
    """NDJSON of an empty list is zero lines — no records, no output."""
    monkeypatch.setattr("eolas_data.schedule.list_entries", lambda: [])
    result = runner.invoke(app, ["schedule", "list", "--ndjson"])
    assert result.exit_code == 0
    assert result.stdout.strip() == ""


# ────────────────────────────────────────────────────────────────────────────
# integrate
# ────────────────────────────────────────────────────────────────────────────

INTEGRATION_RESPONSE = {
    "platform": "meltano",
    "files": {
        "meltano.yml":  "# generated meltano config\nname: tap-eolas\n",
        "README.md":    "# eolas → Meltano\n\nrun `meltano install`\n",
        ".env.example": "EOLAS_API_KEY=your_key\n",
    },
}


@resp_lib.activate
def test_integrate_meltano_writes_files(tmp_path):
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/integrations/meltano",
                 json=INTEGRATION_RESPONSE, status=200)
    out = tmp_path / "my-tap"
    result = runner.invoke(app, ["integrate", "meltano",
                                 "--datasets", "nz_cpi,nz_gdp",
                                 "--output", str(out),
                                 "--api-key", "k"])
    assert result.exit_code == 0
    assert (out / "meltano.yml").read_text().startswith("# generated meltano config")
    assert (out / "README.md").exists()
    assert (out / ".env.example").exists()


@resp_lib.activate
def test_integrate_query_param_passes_datasets(tmp_path):
    """The CLI should send the comma-separated list to the server as-is."""
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/integrations/meltano",
                 json=INTEGRATION_RESPONSE, status=200)
    runner.invoke(app, ["integrate", "meltano",
                        "--datasets", "nz_cpi,nz_gdp,nz_rbnz",
                        "--output", str(tmp_path),
                        "--api-key", "k"])
    sent = resp_lib.calls[0].request.url
    assert "datasets=nz_cpi%2Cnz_gdp%2Cnz_rbnz" in sent or "datasets=nz_cpi,nz_gdp,nz_rbnz" in sent


@resp_lib.activate
def test_integrate_403_shows_upgrade_message(tmp_path):
    """A non-Enterprise key triggers a 403 from the server — CLI must surface
    the server's detail (which says 'Enterprise plan feature')."""
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/integrations/meltano",
                 json={"detail": "This endpoint is an Enterprise plan feature."},
                 status=403)
    result = runner.invoke(app, ["integrate", "meltano",
                                 "--datasets", "nz_cpi",
                                 "--output", str(tmp_path),
                                 "--api-key", "wrong"])
    assert result.exit_code == cli_module.EXIT_AUTH
    assert "Enterprise" in result.stderr
    assert "pricing" in result.stderr


@resp_lib.activate
def test_integrate_refuses_to_overwrite_without_force(tmp_path):
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/integrations/meltano",
                 json=INTEGRATION_RESPONSE, status=200)
    out = tmp_path / "my-tap"
    out.mkdir()
    (out / "meltano.yml").write_text("DO NOT OVERWRITE ME")
    result = runner.invoke(app, ["integrate", "meltano",
                                 "--datasets", "nz_cpi",
                                 "--output", str(out),
                                 "--api-key", "k"])
    assert result.exit_code == 0
    # existing file untouched
    assert (out / "meltano.yml").read_text() == "DO NOT OVERWRITE ME"
    # but other files written
    assert (out / "README.md").exists()
    assert "skipped" in result.output.lower()


@resp_lib.activate
def test_integrate_force_overwrites(tmp_path):
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/integrations/meltano",
                 json=INTEGRATION_RESPONSE, status=200)
    out = tmp_path / "my-tap"
    out.mkdir()
    (out / "meltano.yml").write_text("OLD CONTENT")
    result = runner.invoke(app, ["integrate", "meltano",
                                 "--datasets", "nz_cpi",
                                 "--output", str(out),
                                 "--api-key", "k", "--force"])
    assert result.exit_code == 0
    assert (out / "meltano.yml").read_text().startswith("# generated meltano config")


@resp_lib.activate
def test_integrate_empty_datasets_rejected(tmp_path):
    result = runner.invoke(app, ["integrate", "meltano",
                                 "--datasets", "",
                                 "--output", str(tmp_path),
                                 "--api-key", "k"])
    assert result.exit_code == cli_module.EXIT_USAGE


@resp_lib.activate
def test_integrate_fivetran_routes_correctly(tmp_path):
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/integrations/fivetran",
                 json={"platform": "fivetran",
                       "files": {"fivetran.yml": "fivetran config\n",
                                 "README.md":    "fivetran readme\n"}}, status=200)
    result = runner.invoke(app, ["integrate", "fivetran",
                                 "--datasets", "nz_cpi",
                                 "--output", str(tmp_path),
                                 "--api-key", "k"])
    assert result.exit_code == 0
    assert (tmp_path / "fivetran.yml").exists()


@resp_lib.activate
def test_integrate_adf_routes_correctly(tmp_path):
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/integrations/azure-data-factory",
                 json={"platform": "azure-data-factory",
                       "files": {"linkedService.json": "{}",
                                 "pipeline.json": "{}",
                                 "README.md": "adf"}}, status=200)
    result = runner.invoke(app, ["integrate", "azure-data-factory",
                                 "--datasets", "nz_cpi",
                                 "--output", str(tmp_path),
                                 "--api-key", "k"])
    assert result.exit_code == 0
    assert (tmp_path / "linkedService.json").exists()
    assert (tmp_path / "pipeline.json").exists()


@resp_lib.activate
def test_integrate_json_mode_emits_summary(tmp_path):
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/integrations/meltano",
                 json=INTEGRATION_RESPONSE, status=200)
    result = runner.invoke(app, ["integrate", "meltano",
                                 "--datasets", "nz_cpi",
                                 "--output", str(tmp_path),
                                 "--api-key", "k", "--json"])
    assert result.exit_code == 0
    parsed = json.loads(result.stdout.strip().splitlines()[0])
    assert parsed["platform"] == "meltano"
    assert len(parsed["written"]) == 3
    assert parsed["skipped"] == []


def test_schedule_list_json_output(monkeypatch):
    from eolas_data.schedule import ScheduleEntry
    monkeypatch.setattr("eolas_data.schedule.list_entries", lambda: [
        ScheduleEntry(name="foo", schedule="0 6 * * *", command="eolas get foo --out o.csv"),
        ScheduleEntry(name="bar", schedule="0 7 * * 1", command="eolas get bar --out b.csv"),
    ])
    result = runner.invoke(app, ["schedule", "list", "--json"])
    assert result.exit_code == 0
    parsed = json.loads(result.stdout)
    assert isinstance(parsed, list)
    assert {p["name"] for p in parsed} == {"foo", "bar"}


def test_schedule_list_ndjson_output(monkeypatch):
    from eolas_data.schedule import ScheduleEntry
    monkeypatch.setattr("eolas_data.schedule.list_entries", lambda: [
        ScheduleEntry(name="foo", schedule="0 6 * * *", command="eolas get foo --out o.csv"),
        ScheduleEntry(name="bar", schedule="0 7 * * 1", command="eolas get bar --out b.csv"),
    ])
    result = runner.invoke(app, ["schedule", "list", "--jsonl"])
    assert result.exit_code == 0
    lines = [l for l in result.stdout.splitlines() if l.strip()]
    assert len(lines) == 2
    parsed = [json.loads(l) for l in lines]
    assert {p["name"] for p in parsed} == {"foo", "bar"}


# ────────────────────────────────────────────────────────────────────────────
# download
# ────────────────────────────────────────────────────────────────────────────

BULK_DATASET_META = {
    "name": "nz_cpi",
    "title": "NZ CPI",
    "source": "Stats NZ",
    "namespace": "statsnz",
    "table": "nz_cpi",
}

FAKE_PARQUET = b"PAR1" + b"\x00" * 12 + b"PAR1"


def test_download_help_renders():
    """The download subcommand must appear in --help output."""
    result = runner.invoke(app, ["download", "--help"])
    assert result.exit_code == 0
    assert "download" in result.stdout.lower()
    assert "parquet" in result.stdout.lower()


@resp_lib.activate
def test_download_writes_parquet_to_default_path(tmp_path, monkeypatch):
    """Without --out, the file lands in cwd as <name>.parquet."""
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/datasets/nz_cpi",
                 json=BULK_DATASET_META, status=200)
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/bulk/statsnz/nz_cpi",
                 body=FAKE_PARQUET,
                 content_type="application/octet-stream",
                 status=200)
    # Patch cwd so the default --out resolves inside tmp_path.
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["download", "nz_cpi", "--api-key", "k"])
    assert result.exit_code == 0
    assert (tmp_path / "nz_cpi.parquet").read_bytes() == FAKE_PARQUET


@resp_lib.activate
def test_download_explicit_out_path(tmp_path):
    """--out FILE writes to the specified path."""
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/datasets/nz_cpi",
                 json=BULK_DATASET_META, status=200)
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/bulk/statsnz/nz_cpi",
                 body=FAKE_PARQUET,
                 content_type="application/octet-stream",
                 status=200)
    dest = tmp_path / "output.parquet"
    result = runner.invoke(app, ["download", "nz_cpi",
                                 "--out", str(dest), "--api-key", "k"])
    assert result.exit_code == 0
    assert dest.read_bytes() == FAKE_PARQUET


@resp_lib.activate
def test_download_csv_format(tmp_path, monkeypatch):
    """--format csv sends format=csv_gz to the server and writes a .csv.gz file."""
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/datasets/nz_cpi",
                 json=BULK_DATASET_META, status=200)
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/bulk/statsnz/nz_cpi",
                 body=b"fake gz content",
                 content_type="application/octet-stream",
                 status=200)
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["download", "nz_cpi",
                                 "--format", "csv", "--api-key", "k"])
    assert result.exit_code == 0
    assert (tmp_path / "nz_cpi.csv.gz").exists()
    bulk_req = next(
        c.request for c in resp_lib.calls
        if "/v1/bulk/" in c.request.url
    )
    assert "format=csv_gz" in bulk_req.url


@resp_lib.activate
def test_download_402_exits_auth_code(tmp_path, monkeypatch):
    """HTTP 402 should exit with EXIT_AUTH and mention pricing."""
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/datasets/nz_cpi",
                 json=BULK_DATASET_META, status=200)
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/bulk/statsnz/nz_cpi",
                 json={"detail": "Fresh bulk downloads are a Pro feature. Free accounts get the latest monthly snapshot — see https://eolas.fyi/pricing."},
                 status=402)
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["download", "nz_cpi",
                                 "--freshness", "current", "--api-key", "k"])
    assert result.exit_code == cli_module.EXIT_AUTH
    assert "pricing" in result.stderr.lower() or "pricing" in result.stdout.lower()


@resp_lib.activate
def test_download_403_licence_falls_back_to_live_api(tmp_path, monkeypatch):
    """bulk_export_class=none uses live /data; bulk 403 also falls back."""
    live_csv = b"date,period,value\n2023-01-01,2023Q1,100.0\n"
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/datasets/oecd_gdp",
                 json={**BULK_DATASET_META, "name": "oecd_gdp",
                       "namespace": "oecd", "table": "oecd_gdp",
                       "bulk_export_class": "none"},
                 status=200)
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/datasets/oecd_gdp/data",
                 body=live_csv, content_type="text/csv", status=200)
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["download", "oecd_gdp",
                                 "--format", "csv", "--api-key", "k"])
    assert result.exit_code == 0
    assert (tmp_path / "oecd_gdp.csv").read_bytes() == live_csv


@resp_lib.activate
def test_download_503_exits_api_code(tmp_path, monkeypatch):
    """HTTP 503 (snapshot not ready) should exit with EXIT_API."""
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/datasets/nz_cpi",
                 json=BULK_DATASET_META, status=200)
    resp_lib.add(resp_lib.GET, f"{BASE}/v1/bulk/statsnz/nz_cpi",
                 json={"detail": "Monthly bulk snapshots are still rolling out."},
                 status=503)
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["download", "nz_cpi", "--api-key", "k"])
    assert result.exit_code == cli_module.EXIT_API


def test_download_unknown_format_exits_usage():
    """Unknown --format should exit with EXIT_USAGE before making any HTTP call."""
    result = runner.invoke(app, ["download", "nz_cpi",
                                 "--format", "xlsx", "--api-key", "k"])
    assert result.exit_code == cli_module.EXIT_USAGE


def test_download_unknown_freshness_exits_usage():
    """Unknown --freshness should exit with EXIT_USAGE before making any HTTP call."""
    result = runner.invoke(app, ["download", "nz_cpi",
                                 "--freshness", "yesterday", "--api-key", "k"])
    assert result.exit_code == cli_module.EXIT_USAGE


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_set_key_file_is_created_private_without_a_later_chmod(monkeypatch):
    """The key file is created 0600 by os.open, not widened then chmod'ed (L-P1)."""
    opened = []
    real_open = os.open

    def spy_open(path, flags, mode=0o777, *a, **kw):
        opened.append((str(path), mode))
        return real_open(path, flags, mode, *a, **kw)

    def no_chmod(self, *a, **kw):  # a path-based chmod after the write is the old bug
        raise AssertionError("Path.chmod must not be used for the key file")

    monkeypatch.setattr(os, "open", spy_open)
    monkeypatch.setattr(pathlib.Path, "chmod", no_chmod)
    old_umask = os.umask(0)  # worst case: a permissive umask
    try:
        result = runner.invoke(app, ["auth", "set-key", "--key", "secrettoken123"])
    finally:
        os.umask(old_umask)
    assert result.exit_code == 0
    cfg = cli_module.CONFIG_FILE
    assert (str(cfg), 0o600) in opened
    assert stat.S_IMODE(cfg.stat().st_mode) == 0o600


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_set_key_tightens_a_pre_existing_wide_file():
    cfg = cli_module.CONFIG_FILE
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text("{}")
    cfg.chmod(0o644)
    result = runner.invoke(app, ["auth", "set-key", "--key", "secrettoken123"])
    assert result.exit_code == 0
    assert stat.S_IMODE(cfg.stat().st_mode) == 0o600
