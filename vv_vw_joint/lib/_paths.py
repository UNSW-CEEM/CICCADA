"""
Paths used by vv_vw_joint.

Importing this module puts two folders on sys.path (the same approach as
standard_plots/lib/sources.py):
  - the repository root, so `vv_vw_joint`, `standard_plots` and `oem_analysis`
    import as packages;
  - bms_sa_review/, so the shared rules import as `shared.*` (the shared
    modules themselves import `from shared.ciccada_config import ...`).

Outputs (tables, figures, caches) never go inside the repository. They go to
    %LOCALAPPDATA%/ciccada/vv_vw_joint/<subfolder>
(override the base folder with the environment variable CICCADA_DATA_DIR).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PACKAGE_DIRECTORY = Path(__file__).resolve().parents[1]  # vv_vw_joint/
REPOSITORY_ROOT = PACKAGE_DIRECTORY.parent
SHARED_RULES_PARENT = REPOSITORY_ROOT / "bms_sa_review"  # holds the `shared` package

#: The agreed Volt-VAr worked examples (all three tolerances built in).
BINDING_REQUIREMENT_EXAMPLES_XLSX = (
    SHARED_RULES_PARENT / "shared" / "full_tolerance_binding_requirement_examples.xlsx"
)


def add_repository_paths() -> None:
    """Put the repository root and bms_sa_review/ on sys.path (once)."""
    for path in (REPOSITORY_ROOT, SHARED_RULES_PARENT):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


add_repository_paths()


def local_data_directory() -> Path:
    """%LOCALAPPDATA%/ciccada (or CICCADA_DATA_DIR, or ~/.local/share/ciccada)."""
    override = os.environ.get("CICCADA_DATA_DIR")
    if override:
        return Path(os.path.expandvars(override)).expanduser()
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_DATA_HOME")
    base_path = Path(base) if base else Path.home() / ".local" / "share"
    return base_path / "ciccada"


def output_directory(subfolder: str | None = None, create: bool = False) -> Path:
    """
    Folder for this analysis' outputs, outside the repository:
    <local data directory>/vv_vw_joint[/<subfolder>].
    Subfolders used: "tables", "figures", "cache", "day_tables".
    """
    path = local_data_directory() / "vv_vw_joint"
    if subfolder:
        path = path / subfolder
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path
