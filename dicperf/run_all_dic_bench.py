"""Run all Felix and pyvale 2D/3D DIC benchmarks and write summary CSVs."""

from __future__ import annotations

import argparse
import csv

from dicperf_common import DEFAULT_FRAMES, SENSORS, TIMES_DIR
from run_dic_2d_felix_bench import bench_2d_felix
from run_dic_2d_pyvale_bench import bench_2d_pyvale
from run_dic_3d_felix_bench import bench_3d_felix
from run_dic_3d_pyvale_bench import bench_3d_pyvale


IMPL_ORDER = (
    "pyvale_MULTIWINDOW",
    "pyvale_MULTIWINDOW_RG",
    "felix_raster_simd",
    "felix_rast_rel_simd",
    "felix_reliability_simd",
    "felix_raster_gpu",
    "felix_raster_repair_gpu",
)

# Nearest pyvale.dic baseline for each implementation.
NEAREST_BASELINE = {
    "pyvale_MULTIWINDOW": "pyvale_MULTIWINDOW",
    "pyvale_MULTIWINDOW_RG": "pyvale_MULTIWINDOW_RG",
    "felix_raster_simd": "pyvale_MULTIWINDOW",
    "felix_rast_rel_simd": "pyvale_MULTIWINDOW_RG",
    "felix_reliability_simd": "pyvale_MULTIWINDOW_RG",
    "felix_raster_gpu": "pyvale_MULTIWINDOW",
    "felix_raster_repair_gpu": "pyvale_MULTIWINDOW_RG",
}


def write_summary_csvs(rows: list[dict[str, object]]) -> None:
    TIMES_DIR.mkdir(parents=True, exist_ok=True)
    cases = sorted({str(rr["case"]) for rr in rows})
    table: dict[str, dict[str, float]] = {cc: {} for cc in cases}
    for rr in rows:
        table[str(rr["case"])][str(rr["impl"])] = float(rr["median_ms"])

    time_csv = TIMES_DIR / "dic_perf_cpu_vs_gpu_time.csv"
    with time_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["case", *IMPL_ORDER])
        for cc in cases:
            vals = [
                f"{table[cc][im]:.2f}" if im in table[cc] else ""
                for im in IMPL_ORDER
            ]
            writer.writerow([cc, *vals])
    print(f"[csv] Wrote {time_csv}")

    mult_csv = TIMES_DIR / "dic_perf_cpu_vs_gpu_mult.csv"
    with mult_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["case", *IMPL_ORDER])
        for cc in cases:
            vals = []
            for im in IMPL_ORDER:
                base = NEAREST_BASELINE[im]
                if im in table[cc] and base in table[cc] and table[cc][im] > 0:
                    mult = table[cc][base] / table[cc][im]
                    vals.append(f"{mult:.3f}")
                else:
                    vals.append("")
            writer.writerow([cc, *vals])
    print(f"[csv] Wrote {mult_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run all Felix & pyvale DIC benchmarks and export CSVs"
    )
    parser.add_argument(
        "--res",
        nargs="+",
        choices=list(SENSORS.keys()),
        default=list(SENSORS.keys()),
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("2d", "3d"),
        default=("2d", "3d"),
    )
    parser.add_argument("--frames-5mpx", type=int, default=DEFAULT_FRAMES["5MPx"])
    parser.add_argument(
        "--frames-24mpx", type=int, default=DEFAULT_FRAMES["24MPx"]
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--subset-step", type=int, default=1)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    frames_map = {"5MPx": args.frames_5mpx, "24MPx": args.frames_24mpx}
    all_rows: list[dict[str, object]] = []

    if "2d" in args.modes:
        all_rows.extend(
            bench_2d_pyvale(
                args.res,
                frames_map=frames_map,
                runs=args.runs,
                subset_step=args.subset_step,
                threads=args.threads,
            )
        )
        all_rows.extend(
            bench_2d_felix(
                args.res,
                frames_map=frames_map,
                runs=args.runs,
                subset_step=args.subset_step,
                threads=args.threads,
            )
        )

    if "3d" in args.modes:
        all_rows.extend(
            bench_3d_pyvale(
                args.res,
                frames_map=frames_map,
                runs=args.runs,
                subset_step=args.subset_step,
                threads=args.threads,
            )
        )
        all_rows.extend(
            bench_3d_felix(
                args.res,
                frames_map=frames_map,
                runs=args.runs,
                subset_step=args.subset_step,
                threads=args.threads,
            )
        )

    write_summary_csvs(all_rows)


if __name__ == "__main__":
    main()
