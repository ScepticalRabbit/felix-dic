"""Compare Felix (Zig) vs pyvale (C++) on 2D strain benchmarks."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time

import numpy as np
from pyvale import dic, strain

from bench_common import native_exe, repo_root


ROOT = repo_root()


def run_pyvale_strain(
    nx: int,
    ny: int,
    frames: int,
    window_size: int,
    poly: str,
    form: str,
    runs: int,
    threads: int,
) -> float:
    xx, yy = np.meshgrid(np.arange(nx) * 10, np.arange(ny) * 10)
    u = np.empty((frames, ny, nx), dtype=np.float64)
    v = np.empty((frames, ny, nx), dtype=np.float64)
    for ff in range(frames):
        scale = 0.01 * (ff + 1)
        u[ff] = scale * (0.02 * xx + 0.01 * yy)
        v[ff] = scale * (-0.005 * xx + 0.015 * yy)

    data = dic.Results(ss_x=xx, ss_y=yy, u_px=u, v_px=v)
    q = 4 if poly == "q4" else 9
    kwargs = dict(
        data=data,
        window_size=window_size,
        window_element=q,
        strain_formulation=form.upper(),
        partial_window=1.0,
        num_threads=threads,
        output_results=False,
        print_level=0,
    )

    _ = strain.calculate_2d(**kwargs)
    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = strain.calculate_2d(**kwargs)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
    return statistics.median(times_ms)


def run_felix_strain(
    nx: int,
    ny: int,
    frames: int,
    window_size: int,
    poly: str,
    form: str,
    runs: int,
    threads: int,
) -> float:
    exe = native_exe(ROOT / "zig-out" / "bin" / "bench_strain_2d")
    proc = subprocess.run(
        [
            str(exe),
            "--nx",
            str(nx),
            "--ny",
            str(ny),
            "--frames",
            str(frames),
            "--window-size",
            str(window_size),
            "--poly",
            poly,
            "--form",
            form,
            "--runs",
            str(runs),
            "--threads",
            str(threads),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    line = (proc.stderr or proc.stdout).strip().splitlines()[-1]
    return float(json.loads(line)["median_ms"])


def main() -> int:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--nx", type=int, default=150)
    parser.add_argument("--ny", type=int, default=150)
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--window-size", type=int, default=5)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4, 8])
    args = parser.parse_args()

    cases = [
        ("q4", "almansi"),
        ("q9", "hencky"),
    ]
    for poly, form in cases:
        for nth in args.threads:
            py_ms = run_pyvale_strain(
                args.nx,
                args.ny,
                args.frames,
                args.window_size,
                poly,
                form,
                args.runs,
                nth,
            )
            fz_ms = run_felix_strain(
                args.nx,
                args.ny,
                args.frames,
                args.window_size,
                poly,
                form,
                args.runs,
                nth,
            )
            ratio = py_ms / fz_ms
            print(
                f"strain {poly.upper()} {form:8s} | T={nth:2d} | "
                f"pyvale={py_ms:8.2f} ms | felix={fz_ms:8.2f} ms | "
                f"speedup={ratio:5.2f}x",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
