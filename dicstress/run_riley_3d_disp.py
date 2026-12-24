"""Render 3D world-space ground-truth displacement CSVs (mm) on cam0."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import riley
from riley.python.meshconv import _extract_surface_with_node_idxs


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "out"
CASES = ("tension", "tension_shear")
STRESS_LEVELS = {
    "stressmed": {"tension": 0.50, "tension_shear": 0.50},
    "stresshigh": {"tension": 1.00, "tension_shear": 1.00},
}


def render_disptruth_3d(
    name: str,
    stress_level: str,
    *,
    threads: int,
) -> None:
    exodus_path = OUT_DIR / f"platehole3d_plas_{name}.e"
    if not exodus_path.exists():
        raise FileNotFoundError(
            f"Missing {exodus_path}. Run dicstress/run_fe_3d.py first."
        )

    sim = riley.load_exodus(
        exodus_path,
        disp_keys=("disp_x", "disp_y", "disp_z"),
    )
    block = sim.elem_blocks["connect1"]
    assert sim.disp is not None

    vol_geom = riley.MeshGeometry(
        elem_type=block.elem_type,
        coords=sim.coords,
        connect=(block.connect - 1).astype(np.uintp),
    )
    surf, node_idxs = _extract_surface_with_node_idxs(vol_geom)
    face_z = surf.coords[surf.connect, 2]
    is_planar_z = np.ptp(face_z, axis=1) < 1e-4
    planar_z_vals = np.mean(face_z[is_planar_z], axis=1)
    target_z = float(np.max(planar_z_vals))
    front_mask = is_planar_z & (np.abs(np.mean(face_z, axis=1) - target_z) < 1e-4)
    front_connect = np.ascontiguousarray(surf.connect[front_mask])
    p0 = surf.coords[front_connect[0, 0]]
    p1 = surf.coords[front_connect[0, 1]]
    p2 = surf.coords[front_connect[0, 2]]
    if np.cross(p1 - p0, p2 - p0)[2] < 0.0:
        front_connect = np.ascontiguousarray(
            front_connect[:, [0, 3, 2, 1, 7, 6, 5, 4]]
        )

    y_max = float(np.max(sim.coords[:, 1]))
    top_mask = sim.coords[:, 1] > (y_max - 1e-3)
    uy_top = np.mean(sim.disp[1][top_mask, :], axis=0)
    target_uy = STRESS_LEVELS[stress_level][name] * float(uy_top[-1])
    def_idx = int(np.argmin(np.abs(uy_top - target_uy)))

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

    u_mm = sim.disp[0][node_idxs, def_idx].reshape(-1, 1)
    v_mm = sim.disp[1][node_idxs, def_idx].reshape(-1, 1)
    w_mm = sim.disp[2][node_idxs, def_idx].reshape(-1, 1)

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

    tag = f"{name}_{stress_level}_stereo_disptruth"
    case_out = OUT_DIR / tag
    case_out.mkdir(parents=True, exist_ok=True)

    print(
        f"[riley-3d-disp] Rendering {tag} (frame={def_idx}, "
        f"max|u|={np.max(np.abs(u_mm)):.3f} mm, "
        f"max|v|={np.max(np.abs(v_mm)):.3f} mm, "
        f"max|w|={np.max(np.abs(w_mm)):.3f} mm)..."
    )

    zeros_1 = np.zeros((surf.coords.shape[0], 1), dtype=np.float64)
    for field_idx, field_arr in enumerate((u_mm, v_mm, w_mm)):
        shader = riley.NodalShader(
            field=np.ascontiguousarray(field_arr, dtype=np.float64),
            bits=-1,
            scaling_type=riley.ScaleStrategy.none,
        )
        mesh = riley.create_mesh(
            convention=riley.ConnectConvention(
                elem_type=surf.elem_type,
                elem_axis=riley.EConnectAxis.ROW,
                index_base=0,
                node_order=riley.ENodeOrder.EXODUS,
            ),
            mesh_type=riley.MeshType.quad8,
            coords=surf.coords,
            connect=front_connect,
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

    print(f"[done] Saved 3D world-space CSVs to {case_out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render 3D stereo ground-truth displacement CSVs via Riley"
    )
    parser.add_argument(
        "--cases", nargs="+", choices=list(CASES), default=list(CASES)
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
            render_disptruth_3d(name, stress_level, threads=args.threads)


if __name__ == "__main__":
    main()
