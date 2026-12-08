"""
Real site / circuit IDs used as examples in notebooks, kept OUTSIDE the
repository (public repo: no real ID is ever committed).

They live in the same local file as the standard-plots example sites:
    <ciccada data folder>/example_sites.json
    (%LOCALAPPDATA%\\ciccada\\example_sites.json on Windows;
     ~/.local/share/ciccada/example_sites.json elsewhere)
Override the location with the CICCADA_EXAMPLE_SITES environment variable.

Notebook IDs sit under the "notebook_ids" key, by name:
    {"notebook_ids": {"ami05_example_site": 123, "ami05_blind_sites": [1, 2]}}

    from bms_sa_review.shared.local_ids import example_id   # or: from shared.local_ids ...
    SITE_ID = example_id("ami05_example_site")

No package imports, so it works whichever folder a notebook puts on sys.path.
"""

from __future__ import annotations

import json
import os
from pathlib import Path


def example_ids_path() -> Path:
    override = os.environ.get("CICCADA_EXAMPLE_SITES")
    if override:
        return Path(os.path.expandvars(override)).expanduser()
    # Same folder as standard_plots.sources.example_sites_path(): the parent of
    # the local AMI store (CICCADA_AMI_STORE_DIR), else <LOCALAPPDATA>/ciccada.
    store = os.environ.get("CICCADA_AMI_STORE_DIR")
    if store:
        return (
            Path(os.path.expandvars(store)).expanduser().parent / "example_sites.json"
        )
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_DATA_HOME")
    root = (Path(base) if base else Path.home() / ".local" / "share") / "ciccada"
    return root / "example_sites.json"


def example_id(name: str, default=None):
    """The ID (or list of IDs) stored under notebook_ids[name] in the local file."""
    path = example_ids_path()
    ids = json.loads(path.read_text()).get("notebook_ids", {}) if path.exists() else {}
    if name in ids:
        return ids[name]
    if default is not None:
        return default
    raise KeyError(
        f'No example ID named {name!r} in {path}. Add it under "notebook_ids" '
        f"(this file is outside the repository; real IDs are never committed)."
    )
