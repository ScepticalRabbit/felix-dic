"""Benchmark pyvale 2D DIC across 5MPx and 24MPx."""

from __future__ import annotations

import argparse
import statistics
import time

import numpy as np
from PIL import Image
from pyvale import dic

from dicperf_common import (
    DEFAULT_FRAMES,
    OUT_DIR,
    PYVALE_METHODS,
    SENSORS,
    find_interior_seed,
    load_roi,
)


def bench_2d_pyvale(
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
        roi_mask = load_roi(res_name, "2d")
        seed = list(find_interior_seed(roi_mask))
        prefix = f"tension_{res_name}_2d_noise"
        img_dir = OUT_DIR / prefix

        ref = np.asarray(Image.open(img_dir / f"{prefix}_cam0_frame0.tiff"))
        defo_stack = np.stack(
            [
                np.asarray(
                    Image.open(img_dir / f"{prefix}_cam0_frame{ff}.tiff")
                )
                for ff in range(1, n_frames + 1)
            ],
            axis=0,
        )
        defo_arg = defo_stack[0] if n_frames == 1 else defo_stack

        for method in methods:
            times_ms: list[float] = []
            num_ss = 0
            valid = 0
            for _ in range(runs):
                t0 = time.perf_counter()
                res = dic.calculate_2d(
                    reference=ref,
                    deformed=defo_arg,
                    roi_mask=roi_mask,
                    seed=seed,
                    subset_size=31,
                    subset_step=subset_step,
                    max_displacement=200,
                    correlation_criteria="ZNSSD",
                    shape_function="AFFINE",
                    method=method,
                    optimizer="ICGN",
                    threshold=0.9,
                    num_threads=threads,
                    output_results=False,
                    print_level=0,
                )
                ms = (time.perf_counter() - t0) * 1e3
                times_ms.append(ms)
                u_last = np.ravel(res.u_px[-1])
                num_ss = int(u_last.size)
                valid = int(np.isfinite(u_last).sum())
            med = statistics.median(times_ms)
            print(
                f"[bench-2d-pyvale] {res_name:<5} | {method:<18} | "
                f"frames={n_frames:<2} | valid={valid}/{num_ss} | "
                f"med={med:>8.1f} ms (min={min(times_ms):.1f}, "
                f"max={max(times_ms):.1f})"
            )
            rows.append(
                {
                    "case": f"2d_{res_name}",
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
        description="Benchmark pyvale 2D DIC"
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
    bench_2d_pyvale(
        args.res,
        frames_map=frames_map,
        runs=args.runs,
        subset_step=args.subset_step,
        threads=args.threads,
    )


if __name__ == "__main__":
    main()
