"""Run pyvale C++ 3D stereo DIC on the dicstress 3D benchmark cases."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pyvale.calib as calib_mod
import pyvale.dic as dic


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "out"

CASES = (
    (
        "tension_stressmed_grad_stereo_noise",
        "tension_stressmed_perlin_grad_stereo_noise",
    ),
    (
        "tension_shear_stressmed_grad_stereo_noise",
        "tension_shear_stressmed_perlin_grad_stereo_noise",
    ),
)


def load_calib(path: Path) -> calib_mod.Calib:
    vals: dict[str, float] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        k, v = line.split(",", 1)
        vals[k.strip()] = float(v.strip())
    return calib_mod.Calib(
        cam0_fx_px=vals["cam0_fx_px"],
        cam0_fy_px=vals["cam0_fy_px"],
        cam0_fs_px=vals["cam0_fs_px"],
        cam0_cx_px=vals["cam0_cx_px"],
        cam0_cy_px=vals["cam0_cy_px"],
        cam0_k1=vals["cam0_k1"],
        cam0_k2=vals["cam0_k2"],
        cam0_p1=vals["cam0_p1"],
        cam0_p2=vals["cam0_p2"],
        cam0_k3=vals["cam0_k3"],
        cam1_fx_px=vals["cam1_fx_px"],
        cam1_fy_px=vals["cam1_fy_px"],
        cam1_fs_px=vals["cam1_fs_px"],
        cam1_cx_px=vals["cam1_cx_px"],
        cam1_cy_px=vals["cam1_cy_px"],
        cam1_k1=vals["cam1_k1"],
        cam1_k2=vals["cam1_k2"],
        cam1_p1=vals["cam1_p1"],
        cam1_p2=vals["cam1_p2"],
        cam1_k3=vals["cam1_k3"],
        tx_mm=vals["tx_mm"],
        ty_mm=vals["ty_mm"],
        tz_mm=vals["tz_mm"],
        theta_deg=vals["theta_deg"],
        phi_deg=vals["phi_deg"],
        psi_deg=vals["psi_deg"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run pyvale C++ 3D stereo DIC on dicstress cases"
    )
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()

    roi_path = OUT_DIR / "roi_mask_3d.bin"
    calib_path = OUT_DIR / "calib_stereo.txt"
    roi_mask = (
        np.fromfile(roi_path, dtype=np.uint8).reshape(2056, 2464) > 0
    )
    calib = calib_mod.loadtxt(calib_path)
    seed = [1231, 1995]

    for rr in range(args.runs):
        print(f"=== pyvale C++ 3D Stereo Run {rr + 1}/{args.runs} ===")
        for label, img_dir in CASES:
            src = OUT_DIR / img_dir
            ref = [
                src / f"{img_dir}_cam0_frame0.tiff",
                src / f"{img_dir}_cam1_frame0.tiff",
            ]
            deformed = [
                src / f"{img_dir}_cam0_frame1.tiff",
                src / f"{img_dir}_cam1_frame1.tiff",
            ]
            out_sub = OUT_DIR / "pyvale_dic_3d" / label
            out_sub.mkdir(parents=True, exist_ok=True)

            t0 = time.perf_counter()
            dic.calculate_3d(
                reference=ref,
                deformed=deformed,
                roi_mask=roi_mask,
                calibration=calib,
                seed=seed,
                subset_size=31,
                subset_step=15,
                correlation_criteria="ZNSSD",
                shape_function="AFFINE",
                optimizer="ICGN",
                interpolation_routine="BSPLINE",
                max_iterations=24,
                precision=0.001,
                threshold=0.9,
                num_threads=args.threads,
                max_displacement=600,
                method="MULTIWINDOW_RG",
                output_results=True,
                output_basepath=out_sub,
                output_prefix="dic_results_",
                print_level=0,
            )
            ms = (time.perf_counter() - t0) * 1e3
            print(f"{label:<42} | pyvale_rg        | {ms:>7.1f} ms")


if __name__ == "__main__":
    main()
