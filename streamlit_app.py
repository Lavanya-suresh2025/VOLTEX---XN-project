"""Streamlit Community Cloud entry point for the VOLTEX dashboard.

Cloud runs ``streamlit run streamlit_app.py`` from the repository root, but the
dashboard resolves ``src`` as a package and writes its audit log relative to
``voltex_code``. This shim sets both up, then executes the real app.

The hosted build is replay-only: it serves the saved six-event validation
artifacts and the precomputed figures in
``models/eval/replay_display_cache.json``. Live mode needs the trained model
pickles and market feeds, which are not deployed; the dashboard already
degrades to replay when that path fails.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent / "voltex_code"

os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

runpy.run_path(str(PROJECT_ROOT / "src" / "dashboard" / "app.py"), run_name="__main__")
