"""Run Felix dicstress benchmarks using ./dicstress/run_dicstress."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
OUT_DIR = HERE / "out"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Felix dicstress binary and generate perf/accuracy CSVs"
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--all-solvers", action="store_true")
    parser.add_argument("--save-csvs", action="store_true")
    parser.add_argument("--skip-accuracy", action="store_true")
    args = parser.parse_args()

    exe = HERE / "run_dicstress"
    if not exe.exists():
        raise FileNotFoundError(
            f"Missing {exe}. Run `python dicstress/compile_felix.py` first."
        )

    cmd = [str(exe)]
    if args.all_solvers:
        cmd.append("--all-solvers")
    if args.save_csvs:
        cmd.extend(["--save-dir", str(OUT_DIR / "felix_dic")])

    for rr in range(args.runs):
        print(f"=== Run {rr + 1}/{args.runs} ===")
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    if not args.skip_accuracy and args.save_csvs:
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "accuracy_dicstress.py")],
            cwd=REPO_ROOT,
            check=True,
        )


if __name__ == "__main__":
    main()
