"""Benchmark pyvale 3D stereo DIC across 5MPx and 24MPx."""

from __future__ import annotations

import argparse
import statistics
import time

import numpy as np
import pyvale.calib as calib_mod
import pyvale.dic as dic

from dicperf_common import (
    DEFAULT_FRAMES,
    OUT_DIR,
    PYVALE_METHODS,
    SENSORS,
    find_interior_seed,
    load_roi,
)


def bench_3d_pyvale(
    res_list: list[str],
    *,
    frames_map: dict[str, int],
    runs: int,
    subset_step: int,
    threads: int,
    methods: tuple[str, ...] = PYVALE_METHODS,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for res_name in res_list:
        n_frames = frames_map[res_name]
        roi_mask = load_roi(res_name, "3d")
        seed = list(find_interior_seed(roi_mask))
        calib = calib_mod.loadtxt(OUT_DIR / f"calib_stereo_{res_name}.txt")
        prefix = f"tension_{res_name}_3d_noise"
        img_dir = OUT_DIR / prefix

        ref = [
            img_dir / f"{prefix}_cam0_frame0.tiff",
            img_dir / f"{prefix}_cam1_frame0.tiff",
        ]
        defo = [
            [
                img_dir / f"{prefix}_cam0_frame{ff}.tiff"
                for ff in range(1, n_frames + 1)
            ],
            [
                img_dir / f"{prefix}_cam1_frame{ff}.tiff"
                for ff in range(1, n_frames + 1)
            ],
        ]
        if n_frames == 1:
            defo = [defo[0][0], defo[1][0]]

        for method in methods:
            times_ms: list[float] = []
            num_ss = 0
            valid = 0
            for _ in range(runs):
                t0 = time.perf_counter()
                res = dic.calculate_3d(
                    reference=ref,
                    deformed=defo,
                    roi_mask=roi_mask,
                    calibration=calib,
                    seed=seed,
                    subset_size=31,
                    subset_step=subset_step,
                    correlation_criteria="ZNSSD",
                    shape_function="AFFINE",
                    optimizer="ICGN",
                    interpolation_routine="BSPLINE",
                    max_iterations=24,
                    precision=0.001,
                    threshold=0.9,
                    num_threads=threads,
                    max_displacement=200,
                    method=method,
                    output_results=False,
                    print_level=0,
                )
                ms = (time.perf_counter() - t0) * 1e3
                times_ms.append(ms)
                u_last = np.ravel(res.u_mm[-1])
                num_ss = int(u_last.size)
                valid = int(np.isfinite(u_last).sum())
            med = statistics.median(times_ms)
            print(
                f"[bench-3d-pyvale] {res_name:<5} | {method:<18} | "
                f"frames={n_frames:<2} | valid={valid}/{num_ss} | "
                f"med={med:>8.1f} ms (min={min(times_ms):.1f}, "
                f"max={max(times_ms):.1f})"
            )
            rows.append(
                {
                    "case": f"3d_{res_name}",
                    "impl": f"pyvale_{method}",
                    "frames": n_frames,
                    "num_ss": num_ss,
                    "valid": valid,
                    "median_ms": med,
                    "min_ms": min(times_ms),
                    "max_ms": max(times_ms),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark pyvale 3D stereo DIC"
    )
    parser.add_argument(
        "--res",
        nargs="+",
        choices=list(SENSORS.keys()),
        default=list(SENSORS.keys()),
    )
    parser.add_argument("--frames-5mpx", type=int, default=DEFAULT_FRAMES["5MPx"])
    parser.add_argument(
        "--frames-24mpx", type=int, default=DEFAULT_FRAMES["24MPx"]
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--subset-step", type=int, default=15)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    frames_map = {"5MPx": args.frames_5mpx, "24MPx": args.frames_24mpx}
    bench_3d_pyvale(
        args.res,
        frames_map=frames_map,
        runs=args.runs,
        subset_step=args.subset_step,
        threads=args.threads,
    )


if __name__ == "__main__":
    main()
