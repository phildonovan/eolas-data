"""The dataset-name snapshot and its release gate (review M-S1, 2026-11-28)."""

from __future__ import annotations

import pandas as pd

from eolas_data import _regen_names as regen
from eolas_data._dataset_names import ALL_NAMES, CATALOG_SNAPSHOT_COUNT


def test_snapshot_is_internally_consistent():
    assert CATALOG_SNAPSHOT_COUNT == len(ALL_NAMES) == len(set(ALL_NAMES))
    assert list(ALL_NAMES) == sorted(ALL_NAMES)


def test_diff_reports_added_and_removed():
    added, removed = regen._diff(["a", "b", "c"], ["b", "c", "d", "e"])
    assert added == ["d", "e"]
    assert removed == ["a"]


def test_check_passes_when_snapshot_matches_live(monkeypatch, capsys):
    monkeypatch.setattr(regen, "_live_names", lambda: sorted(ALL_NAMES))
    assert regen.check() == 0
    assert "current" in capsys.readouterr().out


def test_check_fails_and_names_the_drift(monkeypatch, capsys):
    live = sorted(set(ALL_NAMES) - {ALL_NAMES[0]} | {"brand_new_dataset"})
    monkeypatch.setattr(regen, "_live_names", lambda: live)
    assert regen.check() == 1
    out = capsys.readouterr().out
    assert "+ brand_new_dataset" in out
    assert f"- {ALL_NAMES[0]}" in out


def test_regenerate_writes_a_loadable_snapshot(monkeypatch, tmp_path):
    out = tmp_path / "_dataset_names.py"
    monkeypatch.setattr(regen, "_OUT", out)
    monkeypatch.setattr(regen, "_live_names", lambda: ["alpha", "zeta"])
    monkeypatch.setattr(regen, "_snapshot_names", lambda: ["alpha", "old"])
    regen.regenerate()
    ns: dict = {}
    exec(out.read_text(), ns)
    assert ns["ALL_NAMES"] == ("alpha", "zeta")
    assert ns["CATALOG_SNAPSHOT_COUNT"] == 2


def test_live_names_does_not_need_a_key(monkeypatch):
    class FakeClient:
        def list(self):
            return pd.DataFrame({"name": ["b", "a"]})

    monkeypatch.setattr("eolas_data.client.Client", FakeClient)
    assert regen._live_names() == ["a", "b"]
