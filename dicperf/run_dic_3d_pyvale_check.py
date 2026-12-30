"""Check pyvale 3D stereo DIC fields and compare against Felix GPU."""

from __future__ import annotations

import argparse
import time

import numpy as np
import pyvale.calib as calib_mod
import pyvale.dic as dic

from dicperf_common import (
    OUT_DIR,
    SENSORS,
    find_interior_seed,
    load_felix_bin,
    load_roi,
    plot_side_by_side_diff,
    run_felix_cli,
)


def check_res(
    res_name: str,
    *,
    frames: int,
    subset_step: int,
    threads: int,
    pyvale_method: str,
    gpu_strategy: str,
) -> None:
    width, height = SENSORS[res_name]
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
        [img_dir / f"{prefix}_cam0_frame{ff}.tiff" for ff in range(1, frames + 1)],
        [img_dir / f"{prefix}_cam1_frame{ff}.tiff" for ff in range(1, frames + 1)],
    ]
    if frames == 1:
        defo = [defo[0][0], defo[1][0]]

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
        method=pyvale_method,
        output_results=False,
        print_level=0,
    )
    ms_pv = (time.perf_counter() - t0) * 1e3
    pv_x = np.ravel(res.ss_x).astype(np.int32)
    pv_y = np.ravel(res.ss_y).astype(np.int32)
    pv_u = np.ravel(res.u_mm[-1])
    pv_v = np.ravel(res.v_mm[-1])
    pv_w = np.ravel(res.w_mm[-1])
    valid_pv = int(np.isfinite(pv_u).sum())
    print(
        f"[3d-pyvale-check] {res_name} {pyvale_method}: "
        f"valid={valid_pv}/{pv_u.size}, {ms_pv:.1f} ms"
    )

    gpu_dir = OUT_DIR / "check_3d_felix" / f"{res_name}_{gpu_strategy}"
    if not (gpu_dir / "u_mm.bin").exists():
        run_felix_cli(
            mode="3d",
            res_name=res_name,
            frames=frames,
            strategy=gpu_strategy,
            subset_step=subset_step,
            threads=threads,
            save_dir=gpu_dir,
        )
    gpu_data = load_felix_bin(gpu_dir, is_3d=True)

    plot_dir = OUT_DIR / "check_3d_pyvale" / "plots"
    for comp, pv_vals, label in (
        ("u_mm", pv_u, "u [mm]"),
        ("v_mm", pv_v, "v [mm]"),
        ("w_mm", pv_w, "w [mm]"),
    ):
        if comp not in gpu_data:
            continue
        gpu_img = np.full((height, width), np.nan, dtype=np.float64)
        gpu_img[gpu_data["ss_y"], gpu_data["ss_x"]] = gpu_data[comp]
        gpu_at_pv = gpu_img[pv_y, pv_x]

        out_png = plot_dir / f"pyvale_3d_{res_name}_{comp}_vs_gpu.png"
        plot_side_by_side_diff(
            pv_x,
            pv_y,
            pv_vals,
            gpu_at_pv,
            (height, width),
            left_title=f"pyvale 3D {res_name} ({pyvale_method}) {comp}",
            right_title=f"Felix GPU ({gpu_strategy}) {comp}",
            diff_title="Felix GPU - pyvale",
            cbar_label=label,
            out_path=out_png,
        )
        print(f"[plot] Saved {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check pyvale 3D stereo DIC vs Felix GPU fields"
    )
    parser.add_argument(
        "--res",
        nargs="+",
        choices=list(SENSORS.keys()),
        default=list(SENSORS.keys()),
    )
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--subset-step", type=int, default=15)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--method", default="MULTIWINDOW_RG")
    parser.add_argument("--gpu-strategy", default="raster_repair_gpu")
    args = parser.parse_args()

    for res_name in args.res:
        check_res(
            res_name,
            frames=args.frames,
            subset_step=args.subset_step,
            threads=args.threads,
            pyvale_method=args.method,
            gpu_strategy=args.gpu_strategy,
        )


if __name__ == "__main__":
    main()
