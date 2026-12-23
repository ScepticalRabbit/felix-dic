"""Shared execution harness for Felix native benchmarks."""

from __future__ import annotations

import argparse
import datetime
import os
import sys

from bench_common import native_exe, repo_root
from benchmark_catalog import BENCHMARKS, binary_name
from benchmark_runner import run_command


ROOT = repo_root()


def main(name: str | None = None, argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(__doc__)
    if name is None:
        parser.add_argument("benchmark", choices=BENCHMARKS)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--optimize",
        choices=("ReleaseFast", "ReleaseSafe", "Debug"),
        default="ReleaseFast",
    )
    parser.add_argument("--out-root", type=str, default="out/benchmarks")
    parser.add_argument("--binary", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    bench_name = name or args.benchmark
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_dir = (ROOT / args.out_root / bench_name / stamp).resolve()
    binary = (
        ROOT / args.binary
        if args.binary
        else native_exe(ROOT / "bin" / binary_name(bench_name, args.optimize))
    )
    cmd = [
        str(binary),
        "--out-dir",
        os.path.relpath(out_dir, ROOT),
        "--runs",
        str(args.runs),
        "--threads",
        str(args.threads),
    ]
    run_command(cmd, cwd=ROOT, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
