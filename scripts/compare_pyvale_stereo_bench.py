"""Compare Felix (Zig) vs pyvale (C++) on 3D stereo DIC benchmarks."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image
from pyvale import calib, dic

from bench_common import native_exe, repo_root


ROOT = repo_root()


def run_pyvale_stereo(
    meta: dict,
    runs: int,
    threads: int,
    optimizer: str,
) -> float:
    ref0 = np.asarray(Image.open(ROOT / meta["ref0"]))
    ref1 = np.asarray(Image.open(ROOT / meta["ref1"]))
    def0 = np.stack(
        [np.asarray(Image.open(ROOT / pp)) for pp in meta["def0"]]
    )
    def1 = np.stack(
        [np.asarray(Image.open(ROOT / pp)) for pp in meta["def1"]]
    )
    roi_mask = np.fromfile(
        ROOT / meta["roi_mask"], dtype=np.uint8
    ).reshape(meta["height"], meta["width"]).astype(bool)
    calib_params = calib.loadtxt(ROOT / meta["calib"], delimiter=",")

    kwargs = dict(
        reference=[ref0, ref1],
        deformed=[def0, def1],
        roi_mask=roi_mask,
        calibration=calib_params,
        seed=meta["seed"],
        subset_size=meta["subset_size"],
        subset_step=meta["subset_step"],
        max_displacement=meta["max_displacement"],
        correlation_criteria="ZNSSD",
        shape_function="AFFINE",
        method="MULTIWINDOW_RG",
        optimizer=optimizer.upper(),
        max_iterations=24,
        num_threads=threads,
        output_results=False,
        print_level=0,
    )

    _ = dic.calculate_3d(**kwargs)
    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = dic.calculate_3d(**kwargs)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
    return statistics.median(times_ms)


def run_felix_stereo(
    runs: int,
    threads: int,
    optimizer: str,
) -> float:
    exe = native_exe(ROOT / "zig-out" / "bin" / "bench_stereo_3d")
    proc = subprocess.run(
        [
            str(exe),
            "--runs",
            str(runs),
            "--threads",
            str(threads),
            "--optimizer",
            optimizer,
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout.strip())
    return float(payload["median_ms"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Felix vs pyvale on 3D stereo DIC (ex09)"
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--threads", type=int, nargs="+", default=[1, 4, 8]
    )
    parser.add_argument("--optimizer", default="icgn")
    args = parser.parse_args()

    meta_path = (
        ROOT / "data" / "examples" / "ex09_stereo_platehole" / "meta.json"
    )
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))

    print(
        "ex09_stereo_platehole "
        f"(11 def frames, {meta['width']}x{meta['height']}, "
        f"ss={meta['subset_size']}, step={meta['subset_step']}, "
        f"opt={args.optimizer.upper()})"
    )
    print(f"{'Threads':>7} | {'Felix (ms)':>10} | {'pyvale (ms)':>11} | "
          f"{'Speedup':>8}")
    print("-" * 46)

    for tt in args.threads:
        f_ms = run_felix_stereo(args.runs, tt, args.optimizer)
        p_ms = run_pyvale_stereo(meta, args.runs, tt, args.optimizer)
        speedup = p_ms / f_ms if f_ms > 0 else 0.0
        print(
            f"{tt:>7} | {f_ms:>10.2f} | {p_ms:>11.2f} | {speedup:>7.2f}x"
        )


if __name__ == "__main__":
    main()
