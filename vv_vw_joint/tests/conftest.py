"""Put the repository root on sys.path so `vv_vw_joint` imports as a package."""

import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from vv_vw_joint.lib import _paths  # noqa: E402,F401  (adds bms_sa_review for `shared`)
