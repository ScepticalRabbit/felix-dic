"""Build the Felix GPU+CPU run_dicperf binary into ./dicperf/run_dicperf."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile Felix run_dicperf binary with GPU support"
    )
    parser.add_argument("--optimize", default="ReleaseFast")
    parser.add_argument("--simd-width", type=int, default=8)
    parser.add_argument("--rg-simd-width", type=int, default=4)
    parser.add_argument(
        "--bspline-simd", choices=("outer", "inner"), default="outer"
    )
    parser.add_argument("--gpu-arch", default="gfx1103")
    parser.add_argument("--rocm-path", default="/opt/rocm")
    args = parser.parse_args()

    cmd = [
        "zig",
        "build",
        f"-Doptimize={args.optimize}",
        f"-Dsimd-vector-width={args.simd_width}",
        f"-Drg-simd-width={args.rg_simd_width}",
        f"-Dbspline-simd={args.bspline_simd}",
        "-Dgpu=true",
        f"-Dgpu-arch={args.gpu_arch}",
        f"-Drocm-path={args.rocm_path}",
    ]
    print("[compile]", " ".join(cmd))
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    src_bin = REPO_ROOT / "zig-out" / "bin" / "run_dicperf"
    dst_bin = HERE / "run_dicperf"
    shutil.copy2(src_bin, dst_bin)
    print(f"[done] Installed {dst_bin}")


if __name__ == "__main__":
    main()
