"""Helpers for running external commands."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

STATUS_PREFIX = "[video-summary]"


def status(message: str) -> None:
    """Report which pipeline stage is currently running."""
    print(f"{STATUS_PREFIX} {message}", file=sys.stderr, flush=True)


def run_command(command: list[str], cwd: Path | None = None) -> None:
    """Run a required external command and show its output in the terminal."""
    try:
        subprocess.run(command, check=True, cwd=cwd)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"Command failed with exit code {error.returncode}: {command[0]}"
        ) from error


def require_command(command: str) -> None:
    """Raise if an external command is not available on PATH."""
    if shutil.which(command) is None:
        raise RuntimeError(f"{command} was not found on PATH. Install it and try again.")
