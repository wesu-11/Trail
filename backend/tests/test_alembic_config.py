from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]


def test_alembic_fails_closed_without_database_url() -> None:
    env = os.environ.copy()
    env["DATABASE_URL"] = ""
    env.pop("ALLOW_SQLITE", None)
    env["ENVIRONMENT"] = "production"
    # Ignore the developer's repository .env too; the test must prove the
    # migration guard when DATABASE_URL is genuinely absent.
    env["PYTHON_DOTENV_DISABLED"] = "true"

    result = subprocess.run(
        [sys.executable, "-m", "alembic", "current"],
        cwd=BACKEND_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )

    output = result.stdout + result.stderr
    assert result.returncode != 0
    assert "DATABASE_URL" in output
