"""Compile Felix benchmark binaries into ./bin/."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from bench_common import native_exe, repo_root
from benchmark_catalog import BENCHMARKS, binary_name
from benchmark_runner import run_command


ROOT = repo_root()


def compile_benchmarks(
    names: list[str],
    optimize: str = "ReleaseFast",
    dry_run: bool = False,
) -> None:
    bin_dir = ROOT / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["zig", "build", f"-Doptimize={optimize}"]
    run_command(cmd, cwd=ROOT, dry_run=dry_run)
    if dry_run:
        return

    for name in names:
        built = native_exe(ROOT / "zig-out" / "bin" / f"bench_{name}")
        target = native_exe(bin_dir / binary_name(name, optimize))
        shutil.copy2(built, target)
        print(f"[installed] {target.relative_to(ROOT)}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument(
        "benchmarks",
        nargs="*",
        choices=BENCHMARKS,
    )
    parser.add_argument(
        "--optimize",
        choices=("ReleaseFast", "ReleaseSafe", "Debug"),
        default="ReleaseFast",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    selected = args.benchmarks or list(BENCHMARKS)
    compile_benchmarks(selected, args.optimize, args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
