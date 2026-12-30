"""Cython bindings package for Felix."""

import os
import sys
from pathlib import Path

_DLL_DIRS: list[object] = []

if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    raw_dir = os.environ.get("TIFF_BIN_DIR")
    if raw_dir:
        dll_dir = Path(raw_dir)
        if dll_dir.is_dir():
            _DLL_DIRS.append(os.add_dll_directory(str(dll_dir)))
