"""Benchmark all Felix DIC solver variants on dicstress and save perf CSV."""

from __future__ import annotations

import argparse
import csv
import re
import statistics
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
DICSTRESS_OUT = REPO_ROOT / "dicstress" / "out"
LINE_RE = re.compile(
    r"(\S+)\s+\|\s+(\S+)\s+\|\s+valid=\s*(\d+)/(\d+).*?\|\s+([\d.]+)\s+ms"
)

CSV_FIELDS = (
    "case",
    "solver",
    "threads",
    "runs",
    "valid_subsets",
    "total_subsets",
    "median_ms",
    "min_ms",
    "max_ms",
    "speedup_vs_reliability",
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run dicstress perf benchmark for all solver variants"
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=DICSTRESS_OUT / "dicstress_perf.csv",
    )
    args = parser.parse_args()

    exe = REPO_ROOT / "zig-out" / "bin" / "run_dicstress"
    if not exe.exists():
        raise FileNotFoundError(
            f"Missing {exe}. Run `zig build -Doptimize=ReleaseFast` first."
        )

    timings: dict[tuple[str, str], list[float]] = {}
    counts: dict[tuple[str, str], tuple[int, int]] = {}
    order: list[tuple[str, str]] = []

    for _ in range(args.runs):
        proc = subprocess.run(
            [str(exe), "--all-solvers"],
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=True,
        )
        for line in proc.stdout.splitlines():
            match = LINE_RE.match(line.strip())
            if not match:
                continue
            key = (match.group(1), match.group(2))
            if key not in timings:
                order.append(key)
                timings[key] = []
            timings[key].append(float(match.group(5)))
            counts[key] = (int(match.group(3)), int(match.group(4)))

    rel_med: dict[str, float] = {}
    for case_name, solver in order:
        if solver == "reliability":
            rel_med[case_name] = statistics.median(
                timings[(case_name, solver)]
            )

    rows: list[dict[str, str | int | float]] = []
    print(
        f"{'Case':<35} | {'Solver':<13} | {'Valid/Tot':>11} | "
        f"{'Med ms':>7} | {'Min ms':>7} | {'Max ms':>7} | {'vs RG':>6}"
    )
    print("-" * 102)

    for case_name, solver in order:
        vals = timings[(case_name, solver)]
        med_ms = statistics.median(vals)
        min_ms = min(vals)
        max_ms = max(vals)
        n_val, n_tot = counts[(case_name, solver)]
        rg_ms = rel_med.get(case_name)
        speedup = (rg_ms / med_ms) if (rg_ms and med_ms > 0.0) else 0.0

        rows.append({
            "case": case_name,
            "solver": solver,
            "threads": args.threads,
            "runs": args.runs,
            "valid_subsets": n_val,
            "total_subsets": n_tot,
            "median_ms": round(med_ms, 2),
            "min_ms": round(min_ms, 2),
            "max_ms": round(max_ms, 2),
            "speedup_vs_reliability": round(speedup, 3),
        })
        print(
            f"{case_name:<35} | {solver:<13} | "
            f"{n_val:>5}/{n_tot:<5} | {med_ms:>7.1f} | "
            f"{min_ms:>7.1f} | {max_ms:>7.1f} | {speedup:>5.2f}x"
        )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[saved] {args.out_csv} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
