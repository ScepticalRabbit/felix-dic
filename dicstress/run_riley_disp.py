"""Render exact pixel-space ground-truth displacement CSVs via Riley."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import riley


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "out"
CASES = ("tension", "tension_shear")
STRESS_LEVELS = {
    "stressmed": {"tension": 0.50, "tension_shear": 0.25},
    "stresshigh": {"tension": 1.00, "tension_shear": 1.00},
}


def render_disptruth(
    name: str,
    stress_level: str,
    *,
    threads: int,
) -> None:
    exodus_path = OUT_DIR / f"platehole2d_plas_{name}.e"
    if not exodus_path.exists():
        raise FileNotFoundError(
            f"Missing {exodus_path}. Run dicstress/run_fe.py first."
        )

    sim = riley.load_exodus(
        exodus_path,
        disp_keys=("disp_x", "disp_y"),
    )
    block = sim.elem_blocks["connect1"]
    assert sim.disp is not None

    y_max = float(np.max(sim.coords[:, 1]))
    top_mask = sim.coords[:, 1] > (y_max - 1e-3)
    uy_top = np.mean(sim.disp[1][top_mask, :], axis=0)
    target_uy = STRESS_LEVELS[stress_level][name] * float(uy_top[-1])
    def_idx = int(np.argmin(np.abs(uy_top - target_uy)))

    # 5 MPx pinhole camera (no distortion, matches run_riley_speckle.py).
    pixels_num = (2464, 2056)
    pixels_size = (3.45e-6, 3.45e-6)
    focal_length = 50.0e-3
    fov_scale_factor = 0.65

    roi_pos = riley.roi_cent_from_coords(sim.coords)
    cam0_pos = riley.pos_frame_coords(
        sim.coords,
        pixels_num,
        pixels_size,
        focal_length,
        (0.0, 0.0, 0.0),
        fov_scale=fov_scale_factor,
    )

    # Exact pinhole projection of planar z=0 plate:
    # u_px = +disp_x / mm_per_px, v_px = -disp_y / mm_per_px (image y down).
    standoff = abs(float(cam0_pos[2]) - float(roi_pos[2]))
    mm_per_px_x = standoff * pixels_size[0] / focal_length
    mm_per_px_y = standoff * pixels_size[1] / focal_length

    u_px = (sim.disp[0][:, def_idx] / mm_per_px_x).reshape(-1, 1)
    v_px = (-sim.disp[1][:, def_idx] / mm_per_px_y).reshape(-1, 1)

    save_opts = [
        riley.ImageSaveOpts(
            format=riley.ImageFormat.csv,
            file_bits=None,
            scaling=riley.ScaleStrategy.none,
        )
    ]
    cam0 = riley.Camera(
        pixels_num=pixels_num,
        pixels_size=pixels_size,
        pos_world=cam0_pos,
        rot_world=(0.0, 0.0, 0.0),
        roi_cent_world=roi_pos,
        focal_length=focal_length,
        sub_sample=1,
        psf_type=riley.PsfType.pixel_box,
        render_format=riley.RenderFormat.mono,
        background_value=0.0,
        output_files=save_opts,
        distort_model=0,
    )

    tag = f"{name}_{stress_level}_2d_disptruth"
    case_out = OUT_DIR / tag
    case_out.mkdir(parents=True, exist_ok=True)

    print(
        f"[riley-disp] Rendering {tag} (frame={def_idx}, "
        f"max|u_px|={np.max(np.abs(u_px)):.2f}, "
        f"max|v_px|={np.max(np.abs(v_px)):.2f})..."
    )

    zeros_1 = np.zeros((sim.coords.shape[0], 1), dtype=np.float64)
    for field_idx, field_arr in enumerate((u_px, v_px)):
        shader = riley.NodalShader(
            field=np.ascontiguousarray(field_arr, dtype=np.float64),
            bits=-1,
            scaling_type=riley.ScaleStrategy.none,
        )
        mesh = riley.create_mesh(
            convention=riley.ConnectConvention(
                elem_type=block.elem_type,
                elem_axis=riley.EConnectAxis.ROW,
                index_base=1,
                node_order=riley.ENodeOrder.EXODUS,
            ),
            mesh_type=riley.MeshType.quad8,
            coords=sim.coords,
            connect=block.connect,
            disp=(zeros_1, zeros_1, zeros_1),
            shaders=riley.MeshShaderSet(mono=shader),
        )
        config = riley.RasterConfig(
            parallel=threads,
            save_strategy=riley.SaveStrategy.disk,
            output_name_format=(
                f"{tag}_cam{{camera}}_frame{{frame}}_field{field_idx}"
            ),
        )
        riley.raster(mesh, (cam0,), config, out_dir=str(case_out))

    print(f"[done] Saved CSVs to {case_out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render dicstress ground-truth displacement CSVs via Riley"
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=list(CASES),
        default=list(CASES),
    )
    parser.add_argument(
        "--stress-levels",
        nargs="+",
        choices=list(STRESS_LEVELS.keys()),
        default=list(STRESS_LEVELS.keys()),
    )
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    for name in args.cases:
        for stress_level in args.stress_levels:
            render_disptruth(name, stress_level, threads=args.threads)


if __name__ == "__main__":
    main()
