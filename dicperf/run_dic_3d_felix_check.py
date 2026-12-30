"""Check Felix 3D stereo DIC CPU vs GPU fields and save diff plots."""

from __future__ import annotations

import argparse

from dicperf_common import (
    OUT_DIR,
    SENSORS,
    load_felix_bin,
    plot_side_by_side_diff,
    run_felix_cli,
)


def check_res(
    res_name: str,
    *,
    frames: int,
    subset_step: int,
    threads: int,
    cpu_strategy: str,
    gpu_strategy: str,
) -> None:
    width, height = SENSORS[res_name]
    cpu_dir = OUT_DIR / "check_3d_felix" / f"{res_name}_{cpu_strategy}"
    gpu_dir = OUT_DIR / "check_3d_felix" / f"{res_name}_{gpu_strategy}"
    plot_dir = OUT_DIR / "check_3d_felix" / "plots"

    ms_cpu, nss_c, val_c = run_felix_cli(
        mode="3d",
        res_name=res_name,
        frames=frames,
        strategy=cpu_strategy,
        subset_step=subset_step,
        threads=threads,
        save_dir=cpu_dir,
    )
    print(
        f"[3d-check] {res_name} {cpu_strategy}: "
        f"valid={val_c}/{nss_c}, {ms_cpu:.1f} ms"
    )

    ms_gpu, nss_g, val_g = run_felix_cli(
        mode="3d",
        res_name=res_name,
        frames=frames,
        strategy=gpu_strategy,
        subset_step=subset_step,
        threads=threads,
        save_dir=gpu_dir,
    )
    print(
        f"[3d-check] {res_name} {gpu_strategy}: "
        f"valid={val_g}/{nss_g}, {ms_gpu:.1f} ms"
    )

    cpu_data = load_felix_bin(cpu_dir, is_3d=True)
    gpu_data = load_felix_bin(gpu_dir, is_3d=True)

    for comp, label in (
        ("u_mm", "u [mm]"),
        ("v_mm", "v [mm]"),
        ("w_mm", "w [mm]"),
    ):
        if comp not in cpu_data or comp not in gpu_data:
            continue
        out_png = plot_dir / f"felix_3d_{res_name}_{comp}_cpu_vs_gpu.png"
        plot_side_by_side_diff(
            cpu_data["ss_x"],
            cpu_data["ss_y"],
            cpu_data[comp],
            gpu_data[comp],
            (height, width),
            left_title=f"Felix 3D {res_name} CPU ({cpu_strategy}) {comp}",
            right_title=f"Felix 3D {res_name} GPU ({gpu_strategy}) {comp}",
            diff_title="GPU - CPU",
            cbar_label=label,
            out_path=out_png,
        )
        print(f"[plot] Saved {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check Felix 3D CPU vs GPU displacement fields"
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
    parser.add_argument("--cpu-strategy", default="rast_rel_simd")
    parser.add_argument("--gpu-strategy", default="raster_repair_gpu")
    args = parser.parse_args()

    for res_name in args.res:
        check_res(
            res_name,
            frames=args.frames,
            subset_step=args.subset_step,
            threads=args.threads,
            cpu_strategy=args.cpu_strategy,
            gpu_strategy=args.gpu_strategy,
        )


if __name__ == "__main__":
    main()
