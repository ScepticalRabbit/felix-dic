"""Build the Felix run_dicstress binary into ./dicstress/run_dicstress."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile Felix run_dicstress binary into ./dicstress/"
    )
    parser.add_argument("--optimize", default="ReleaseFast")
    parser.add_argument("--simd-width", type=int, default=8)
    parser.add_argument("--rg-simd-width", type=int, default=4)
    parser.add_argument(
        "--bspline-simd", choices=("outer", "inner"), default="outer"
    )
    args = parser.parse_args()

    cmd = [
        "zig",
        "build",
        f"-Doptimize={args.optimize}",
        f"-Dsimd-vector-width={args.simd_width}",
        f"-Drg-simd-width={args.rg_simd_width}",
        f"-Dbspline-simd={args.bspline_simd}",
    ]
    print("[compile]", " ".join(cmd))
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    src_bin = REPO_ROOT / "zig-out" / "bin" / "run_dicstress"
    dst_bin = HERE / "run_dicstress"
    shutil.copy2(src_bin, dst_bin)
    print(f"[done] Installed {dst_bin}")


if __name__ == "__main__":
    main()
