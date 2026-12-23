"""Shared path and executable helpers for Felix benchmark scripts."""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def native_exe(path: Path) -> Path:
    if os.name == "nt" and path.suffix != ".exe":
        return path.with_suffix(".exe")
    return path
