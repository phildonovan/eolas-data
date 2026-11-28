"""Regenerate ``_dataset_names.py`` from the live API.

Run before each release:

    python -m eolas_data._regen_names           # rewrite the snapshot
    python -m eolas_data._regen_names --check   # exit 1 if the snapshot is stale

``GET /v1/datasets`` is public, so no API key is needed. If a key is set it is
used as normal (env var -> keyring -> ``~/.eolas/config.json``).

Both modes print the names added to and removed from the catalogue since the
last snapshot. ``--check`` writes nothing; it is the release gate run by the
``Pre-release gate`` and ``Publish to PyPI`` workflows and by
``scripts/preflight.sh``, so a release cannot ship a stale snapshot.
"""
from __future__ import annotations

import datetime as _dt
import pathlib as _pathlib
import sys as _sys

_OUT = _pathlib.Path(__file__).with_name("_dataset_names.py")


def _live_names() -> list[str]:
    from .client import Client

    df = Client().list()
    return sorted(df["name"].tolist())


def _snapshot_names() -> list[str]:
    from ._dataset_names import ALL_NAMES

    return list(ALL_NAMES)


def _diff(old: list[str], new: list[str]) -> tuple[list[str], list[str]]:
    return sorted(set(new) - set(old)), sorted(set(old) - set(new))


def _print_diff(added: list[str], removed: list[str]) -> None:
    print(f"added ({len(added)}):")
    for n in added:
        print(f"  + {n}")
    print(f"removed ({len(removed)}):")
    for n in removed:
        print(f"  - {n}")


def check() -> int:
    """Return 0 if the shipped snapshot matches the live catalogue, else 1."""
    added, removed = _diff(_snapshot_names(), _live_names())
    if not added and not removed:
        print("dataset-name snapshot is current")
        return 0
    _print_diff(added, removed)
    print(
        "dataset-name snapshot is STALE - run `python -m eolas_data._regen_names`, "
        "commit the result, then release.",
        file=_sys.stderr,
    )
    return 1


def regenerate() -> None:
    names = _live_names()
    added, removed = _diff(_snapshot_names(), names)
    today = _dt.date.today().isoformat()

    out = _OUT
    lines: list[str] = []
    lines.append('"""')
    lines.append("Type stubs for dataset names.")
    lines.append("")
    lines.append("Auto-generated from https://api.eolas.nz/v1/datasets at release time.")
    lines.append(f"Snapshot: {today} ({len(names)} datasets).")
    lines.append("Regenerate before each release with `python -m eolas_data._regen_names`.")
    lines.append("")
    lines.append("At runtime this is just a string — `Literal[...]` only constrains static type")
    lines.append("checkers like mypy/pyright, so passing a name not in this list still works,")
    lines.append("it just doesn't autocomplete.")
    lines.append('"""')
    lines.append("from typing import Literal")
    lines.append("")
    lines.append(f'CATALOG_SNAPSHOT_DATE = "{today}"')
    lines.append(f"CATALOG_SNAPSHOT_COUNT = {len(names)}")
    lines.append("")
    lines.append("DatasetName = Literal[")
    for n in names:
        lines.append(f"    {n!r},")
    lines.append("]")
    lines.append("")
    lines.append("ALL_NAMES: tuple[str, ...] = (")
    for n in names:
        lines.append(f"    {n!r},")
    lines.append(")")
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {len(names)} datasets to {out}")
    _print_diff(added, removed)


if __name__ == "__main__":
    if "--check" in _sys.argv[1:]:
        raise SystemExit(check())
    regenerate()