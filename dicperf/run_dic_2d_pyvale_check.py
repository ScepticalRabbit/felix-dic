"""Check pyvale 2D DIC fields and compare against Felix GPU."""

from __future__ import annotations

import argparse
import time

import numpy as np
from PIL import Image
from pyvale import dic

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
    roi_mask = load_roi(res_name, "2d")
    seed = list(find_interior_seed(roi_mask))
    prefix = f"tension_{res_name}_2d_noise"
    img_dir = OUT_DIR / prefix

    ref = np.asarray(Image.open(img_dir / f"{prefix}_cam0_frame0.tiff"))
    defo_stack = np.stack(
        [
            np.asarray(Image.open(img_dir / f"{prefix}_cam0_frame{ff}.tiff"))
            for ff in range(1, frames + 1)
        ],
        axis=0,
    )
    defo_arg = defo_stack[0] if frames == 1 else defo_stack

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
        method=pyvale_method,
        optimizer="ICGN",
        threshold=0.9,
        num_threads=threads,
        output_results=False,
        print_level=0,
    )
    ms_pv = (time.perf_counter() - t0) * 1e3
    pv_x = np.ravel(res.ss_x).astype(np.int32)
    pv_y = np.ravel(res.ss_y).astype(np.int32)
    pv_u = np.ravel(res.u_px[-1])
    pv_v = np.ravel(res.v_px[-1])
    valid_pv = int(np.isfinite(pv_u).sum())
    print(
        f"[2d-pyvale-check] {res_name} {pyvale_method}: "
        f"valid={valid_pv}/{pv_u.size}, {ms_pv:.1f} ms"
    )

    gpu_dir = OUT_DIR / "check_2d_felix" / f"{res_name}_{gpu_strategy}"
    if not (gpu_dir / "u.bin").exists():
        run_felix_cli(
            mode="2d",
            res_name=res_name,
            frames=frames,
            strategy=gpu_strategy,
            subset_step=subset_step,
            threads=threads,
            save_dir=gpu_dir,
        )
    gpu_data = load_felix_bin(gpu_dir, is_3d=False)

    # Align GPU values onto pyvale subset coordinates via image lookup.
    plot_dir = OUT_DIR / "check_2d_pyvale" / "plots"
    for comp, pv_vals, label in (
        ("u", pv_u, "u [px]"),
        ("v", pv_v, "v [px]"),
    ):
        gpu_img = np.full((height, width), np.nan, dtype=np.float64)
        gpu_img[gpu_data["ss_y"], gpu_data["ss_x"]] = gpu_data[comp]
        gpu_at_pv = gpu_img[pv_y, pv_x]

        out_png = plot_dir / f"pyvale_2d_{res_name}_{comp}_vs_gpu.png"
        plot_side_by_side_diff(
            pv_x,
            pv_y,
            pv_vals,
            gpu_at_pv,
            (height, width),
            left_title=f"pyvale 2D {res_name} ({pyvale_method}) {comp}",
            right_title=f"Felix GPU ({gpu_strategy}) {comp}",
            diff_title="Felix GPU - pyvale",
            cbar_label=label,
            out_path=out_png,
        )
        print(f"[plot] Saved {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check pyvale 2D DIC vs Felix GPU displacement fields"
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
