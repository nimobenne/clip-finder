"""The same checks run locally and in CI, without models or keys."""

import subprocess
import sys


def main() -> None:
    for args in (["ruff", "check", "."], ["mypy"], ["pytest", "-q"]):
        result = subprocess.run([sys.executable, "-m", *args], check=False)
        if result.returncode:
            raise SystemExit(result.returncode)
