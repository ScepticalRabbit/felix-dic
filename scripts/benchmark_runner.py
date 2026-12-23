"""Subprocess command runner for Felix benchmarks."""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path


def run_command(
    command: list[str],
    cwd: Path,
    dry_run: bool = False,
) -> subprocess.CompletedProcess[str] | None:
    print(shlex.join(command), flush=True)
    if dry_run:
        return None
    return subprocess.run(command, cwd=cwd, check=True)
