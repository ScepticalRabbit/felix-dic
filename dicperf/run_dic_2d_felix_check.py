"""Run pyvale + all Felix 2D algorithms and save displacement + diff maps."""

from __future__ import annotations

import argparse
import time

import numpy as np
from PIL import Image
from pyvale import dic

from dicperf_common import (
    FELIX_STRATEGIES,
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
) -> None:
    width, height = SENSORS[res_name]
    roi_mask = load_roi(res_name, "2d")
    seed = list(find_interior_seed(roi_mask))
    prefix = f"tension_{res_name}_2d_noise"
    img_dir = OUT_DIR / prefix

    out_dir = OUT_DIR / f"dispfields_{res_name}_2d"
    out_dir.mkdir(parents=True, exist_ok=True)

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
    pv_res = dic.calculate_2d(
        reference=ref,
        deformed=defo_arg,
        roi_mask=roi_mask,
        seed=seed,
        subset_size=31,
        subset_step=subset_step,
        max_displacement=200,
        correlation_criteria="ZNSSD",
        shape_function="AFFINE",
        method="MULTIWINDOW_RG",
        optimizer="ICGN",
        threshold=0.9,
        num_threads=threads,
        output_results=False,
        print_level=0,
    )
    ms_pv = (time.perf_counter() - t0) * 1e3
    pv_x = np.ravel(pv_res.ss_x).astype(np.int32)
    pv_y = np.ravel(pv_res.ss_y).astype(np.int32)
    pv_u = np.ravel(pv_res.u_px[-1])
    pv_v = np.ravel(pv_res.v_px[-1])
    print(
        f"[2d-check] {res_name} pyvale_MULTIWINDOW_RG: "
        f"valid={int(np.isfinite(pv_u).sum())}/{pv_u.size}, {ms_pv:.1f} ms"
    )

    for strat in FELIX_STRATEGIES:
        bin_dir = out_dir / f"bin_{strat}"
        ms_fx, nss, val = run_felix_cli(
            mode="2d",
            res_name=res_name,
            frames=frames,
            strategy=strat,
            subset_step=subset_step,
            threads=threads,
            save_dir=bin_dir,
        )
        print(
            f"[2d-check] {res_name} felix_{strat}: "
            f"valid={val}/{nss}, {ms_fx:.1f} ms"
        )
        fx_data = load_felix_bin(bin_dir, is_3d=False)

        for comp, pv_vals, label in (
            ("u", pv_u, "u [px]"),
            ("v", pv_v, "v [px]"),
        ):
            fx_img = np.full((height, width), np.nan, dtype=np.float64)
            fx_img[fx_data["ss_y"], fx_data["ss_x"]] = fx_data[comp]
            fx_at_pv = fx_img[pv_y, pv_x]

            out_png = out_dir / f"{strat}_{comp}_vs_pyvale_rg.png"
            plot_side_by_side_diff(
                pv_x,
                pv_y,
                pv_vals,
                fx_at_pv,
                (height, width),
                left_title=f"pyvale MULTIWINDOW_RG ({res_name}) {comp}",
                right_title=f"Felix {strat} ({res_name}) {comp}",
                diff_title=f"Diff: Felix {strat} - pyvale RG",
                cbar_label=label,
                out_path=out_png,
            )
            print(f"[plot] Saved {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate 2D displacement fields and diffs vs pyvale RG"
    )
    parser.add_argument(
        "--res",
        nargs="+",
        choices=list(SENSORS.keys()),
        default=["5MPx"],
    )
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--subset-step", type=int, default=15)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    for res_name in args.res:
        check_res(
            res_name,
            frames=args.frames,
            subset_step=args.subset_step,
            threads=args.threads,
        )


if __name__ == "__main__":
    main()
