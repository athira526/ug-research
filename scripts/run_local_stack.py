from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    api_process = subprocess.Popen(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "run_api.py")],
        cwd=PROJECT_ROOT,
    )
    dashboard_process = subprocess.Popen(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "run_dashboard.py")],
        cwd=PROJECT_ROOT,
    )

    try:
        api_code = api_process.wait()
        dashboard_code = dashboard_process.wait()
        return api_code or dashboard_code
    except KeyboardInterrupt:
        api_process.terminate()
        dashboard_process.terminate()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
