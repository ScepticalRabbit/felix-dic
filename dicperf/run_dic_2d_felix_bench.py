"""Benchmark Felix 2D DIC (CPU SIMD + GPU) across 5MPx and 24MPx."""

from __future__ import annotations

import argparse
import statistics

from dicperf_common import (
    DEFAULT_FRAMES,
    FELIX_STRATEGIES,
    SENSORS,
    run_felix_cli,
)


def bench_2d_felix(
    res_list: list[str],
    *,
    frames_map: dict[str, int],
    runs: int,
    subset_step: int,
    threads: int,
    seed_strategy: str = "fft_multi_win",
    strategies: tuple[str, ...] = FELIX_STRATEGIES,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for res_name in res_list:
        n_frames = frames_map[res_name]
        for strat in strategies:
            times_ms: list[float] = []
            num_ss = 0
            valid = 0
            for _ in range(runs):
                ms, num_ss, valid = run_felix_cli(
                    mode="2d",
                    res_name=res_name,
                    frames=n_frames,
                    strategy=strat,
                    seed_strategy=seed_strategy,
                    subset_step=subset_step,
                    threads=threads,
                )
                times_ms.append(ms)
            med = statistics.median(times_ms)
            print(
                f"[bench-2d-felix] {res_name:<5} | {strat:<18} | "
                f"frames={n_frames:<2} | valid={valid}/{num_ss} | "
                f"med={med:>8.1f} ms (min={min(times_ms):.1f}, "
                f"max={max(times_ms):.1f})"
            )
            rows.append(
                {
                    "case": f"2d_{res_name}",
                    "impl": f"felix_{strat}",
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
        description="Benchmark Felix 2D DIC (CPU SIMD & GPU)"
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
    parser.add_argument(
        "--seed-strategy",
        choices=("fft_multi_win", "fft_multi_win_then_prev_frame"),
        default="fft_multi_win",
    )
    args = parser.parse_args()

    frames_map = {"5MPx": args.frames_5mpx, "24MPx": args.frames_24mpx}
    bench_2d_felix(
        args.res,
        frames_map=frames_map,
        runs=args.runs,
        subset_step=args.subset_step,
        threads=args.threads,
        seed_strategy=args.seed_strategy,
    )


if __name__ == "__main__":
    main()
