"""Launch the VOLTEX Streamlit dashboard from the project root.

Streamlit must run with ``voltex_code`` as the working directory: the agent's
audit log and metrics writer use paths relative to it, and ``src`` is imported
as a package. This wrapper makes the app launchable from anywhere.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> None:
    os.chdir(PROJECT_ROOT)
    sys.path.insert(0, str(PROJECT_ROOT))

    from streamlit.web import cli as stcli

    sys.argv = ["streamlit", "run", str(PROJECT_ROOT / "src" / "dashboard" / "app.py"), *sys.argv[1:]]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
