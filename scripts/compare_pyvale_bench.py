"""Compare Felix (Zig) vs pyvale (C++) on ex04 and ex02 benchmarks."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
from pyvale import dic

from bench_common import native_exe, repo_root
from benchmark_catalog import binary_name


ROOT = repo_root()


def _load_meta(example: str) -> dict:
    path = ROOT / "data" / "examples" / example / "meta.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _load_roi(meta: dict) -> np.ndarray:
    raw = np.fromfile(ROOT / meta["roi_mask"], dtype=np.uint8)
    return raw.reshape((meta["height"], meta["width"])).astype(bool)


def run_pyvale_bench(example: str, runs: int, threads: int) -> dict:
    meta = _load_meta(example)
    roi_mask = _load_roi(meta)
    ref_path = ROOT / meta["ref"]
    def_paths = [ROOT / pp for pp in meta["def"]]
    seed = meta["seed"]

    kwargs = dict(
        reference=ref_path,
        deformed=def_paths,
        roi_mask=roi_mask,
        seed=seed,
        subset_size=meta["subset_size"],
        subset_step=meta["subset_step"],
        max_displacement=meta["max_displacement"],
        correlation_criteria="ZNSSD",
        shape_function="AFFINE",
        optimizer="ICGN",
        max_iterations=24,
        method="MULTIWINDOW_RG",
        num_threads=threads,
        output_results=False,
        print_level=0,
    )

    # Warmup
    warm = dic.calculate_2d(**kwargs)
    num_ss = int(warm.ss_x.size)
    num_frames = len(def_paths)

    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = dic.calculate_2d(**kwargs)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    med_ms = statistics.median(times_ms)
    return {
        "engine": "pyvale_cpp",
        "benchmark": example,
        "threads": threads,
        "runs": runs,
        "frames": num_frames,
        "subsets": num_ss,
        "median_ms": round(med_ms, 3),
        "mean_ms": round(statistics.mean(times_ms), 3),
        "min_ms": round(min(times_ms), 3),
        "max_ms": round(max(times_ms), 3),
        "subsets_per_s": round(
            (num_ss * num_frames) / (med_ms / 1000.0), 1
        ),
    }


def run_felix_bench(
    example: str,
    runs: int,
    threads: int,
    optimize: str,
) -> dict:
    exe = native_exe(ROOT / "bin" / binary_name(example, optimize))
    proc = subprocess.run(
        [str(exe), "--runs", str(runs), "--threads", str(threads)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    text = (proc.stderr or proc.stdout).strip().splitlines()[-1]
    data = json.loads(text)
    data["engine"] = f"felix_zig_{optimize.lower()}"
    return data


def main() -> int:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument(
        "--threads",
        type=int,
        nargs="+",
        default=[1, 4],
    )
    parser.add_argument(
        "--optimize",
        choices=("ReleaseFast", "ReleaseSafe"),
        default="ReleaseFast",
    )
    args = parser.parse_args()

    examples = ("ex04_dic_challenge", "ex02_plate_with_hole")
    for ex in examples:
        for nth in args.threads:
            py_res = run_pyvale_bench(ex, args.runs, nth)
            fz_res = run_felix_bench(ex, args.runs, nth, args.optimize)
            ratio = py_res["median_ms"] / fz_res["median_ms"]
            print(
                f"{ex:22s} | T={nth:2d} | "
                f"pyvale={py_res['median_ms']:8.2f} ms | "
                f"felix={fz_res['median_ms']:8.2f} ms | "
                f"speedup={ratio:.2f}x",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
