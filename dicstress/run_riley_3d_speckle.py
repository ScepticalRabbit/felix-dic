"""Render dicstress 3D stereo speckle pairs + calib_stereo.txt via Riley."""

from __future__ import annotations

import argparse
import copy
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
LIGHT_MODES = ("perlin", "perlin_grad")


def write_calib_file(
    out_path: Path,
    pixels_num: tuple[int, int],
    pixels_size: tuple[float, float],
    focal_length: float,
    cam0_pos: tuple[float, float, float],
    cam1_pos: tuple[float, float, float],
    stereo_angle_deg: float,
) -> None:
    fx = focal_length / pixels_size[0]
    fy = focal_length / pixels_size[1]
    cx = 0.5 * pixels_num[0]
    cy = 0.5 * pixels_num[1]
    # Relative translation from cam0 to cam1 in camera-0 coordinates (mm).
    # OpenCV / pyvale extrinsics: X_cam1 = R * X_cam0 + t.
    # In cam0 coordinates (X right, Y down, Z forward = -Z_world):
    c1_in_cam0 = np.array(
        [
            float(cam1_pos[0]) - float(cam0_pos[0]),
            -(float(cam1_pos[1]) - float(cam0_pos[1])),
            -(float(cam1_pos[2]) - float(cam0_pos[2])),
        ],
        dtype=np.float64,
    )
    phi = np.deg2rad(stereo_angle_deg)
    rot_y = np.array(
        [
            [np.cos(phi), 0.0, np.sin(phi)],
            [0.0, 1.0, 0.0],
            [-np.sin(phi), 0.0, np.cos(phi)],
        ],
        dtype=np.float64,
    )
    t_vec = -rot_y @ c1_in_cam0
    tx, ty, tz = float(t_vec[0]), float(t_vec[1]), float(t_vec[2])

    lines = [
        f"cam0_fx_px,{fx:.12f}",
        f"cam0_fy_px,{fy:.12f}",
        "cam0_fs_px,0.000000000000",
        f"cam0_cx_px,{cx:.12f}",
        f"cam0_cy_px,{cy:.12f}",
        "cam0_k1,0.0",
        "cam0_k2,0.0",
        "cam0_p1,0.0",
        "cam0_p2,0.0",
        "cam0_k3,0.0",
        f"cam1_fx_px,{fx:.12f}",
        f"cam1_fy_px,{fy:.12f}",
        "cam1_fs_px,0.000000000000",
        f"cam1_cx_px,{cx:.12f}",
        f"cam1_cy_px,{cy:.12f}",
        "cam1_k1,0.0",
        "cam1_k2,0.0",
        "cam1_p1,0.0",
        "cam1_p2,0.0",
        "cam1_k3,0.0",
        f"tx_mm,{tx:.12f}",
        f"ty_mm,{ty:.12f}",
        f"tz_mm,{tz:.12f}",
        "theta_deg,0.0",
        f"phi_deg,{stereo_angle_deg:.12f}",
        "psi_deg,0.0",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_case(
    name: str,
    stress_level: str,
    light_mode: str,
    *,
    threads: int,
    speckle_px: float,
    sub_sample: int,
    psf_sigma: float,
    stereo_angle_deg: float,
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

    # Extract QUAD8 front surface (z == z_max) from 3D HEX20 volume so all
    # faces have non-degenerate planar UVs (no zero-area side walls).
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
    # Ensure outward normal faces +z (towards cam0) so Riley does not backface-cull.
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
    frame_idxs = [0, def_idx]
    disp = tuple(
        np.ascontiguousarray(item[node_idxs][:, frame_idxs])
        for item in sim.disp
    )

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
    cam1_rot = (0.0, float(np.deg2rad(stereo_angle_deg)), 0.0)
    cam1_pos = riley.pos_frame_coords(
        sim.coords,
        pixels_num,
        pixels_size,
        focal_length,
        cam1_rot,
        fov_scale=fov_scale_factor,
    )

    calib_path = OUT_DIR / "calib_stereo.txt"
    write_calib_file(
        calib_path,
        pixels_num,
        pixels_size,
        focal_length,
        cam0_pos,
        cam1_pos,
        stereo_angle_deg,
    )

    standoff = abs(float(cam0_pos[2]) - float(roi_pos[2]))
    mm_per_px = standoff * pixels_size[0] / focal_length
    cell_size_mm = speckle_px * mm_per_px

    xy = np.ascontiguousarray(surf.coords[:, :2], dtype=np.float64)
    xy_min = np.min(xy, axis=0)
    xy_span = float(np.max(np.max(xy, axis=0) - xy_min))
    uvs = np.ascontiguousarray((xy - xy_min) / xy_span, dtype=np.float64)
    perlin = riley.SpeckleShader(
        uvs=uvs,
        params=riley.Perlin2DParams(
            foreground=0.2,
            background=0.8,
            cell_size=cell_size_mm,
        ),
    )

    if light_mode == "perlin_grad":
        light = riley.FunctionShader(
            builtin=riley.FuncShaderBuiltin.linear,
            coord_mode=riley.FuncCoordMode.world_reference,
            params=riley.FuncShaderParams(
                linear_coeffs=(0.50, 0.014, 0.010),
            ),
            bits=-1,
            scaling_type=riley.ScaleStrategy.none,
        )
        channel = riley.Register(riley.RegisterKind.channel, 0)
        parameter = riley.Register(riley.RegisterKind.parameter, 0)
        mono_shader = riley.ShaderPipe(
            stages=(
                riley.ShaderSource(perlin, channel),
                riley.ShaderSource(light, parameter),
            ),
            resolver=riley.ShaderResolver(
                riley.ResolverKind.modulate,
                registers=(channel,),
                factor=parameter,
            ),
        )
    else:
        mono_shader = perlin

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
        disp=disp,
        shaders=riley.MeshShaderSet(mono=mono_shader),
    )

    save_opts = [
        riley.ImageSaveOpts(
            format=riley.ImageFormat.tiff,
            file_bits=8,
            scaling=riley.ScaleStrategy.fixed,
            scaling_min=0.0,
            scaling_max=1.0,
        )
    ]
    cam0 = riley.Camera(
        pixels_num=pixels_num,
        pixels_size=pixels_size,
        pos_world=cam0_pos,
        rot_world=(0.0, 0.0, 0.0),
        roi_cent_world=roi_pos,
        focal_length=focal_length,
        sub_sample=sub_sample,
        psf_type=riley.PsfType.gaussian,
        psf_sigma_x=psf_sigma,
        psf_sigma_y=psf_sigma,
        render_format=riley.RenderFormat.mono,
        background_value=0.0,
        output_files=save_opts,
        distort_model=0,
    )
    cam1 = copy.deepcopy(cam0)
    cam1.pos_world = cam1_pos
    cam1.rot_world = cam1_rot

    tag = f"{name}_{stress_level}_{light_mode}_stereo"
    case_out = OUT_DIR / tag
    case_out.mkdir(parents=True, exist_ok=True)

    config = riley.RasterConfig(
        parallel=threads,
        save_strategy=riley.SaveStrategy.disk,
        output_name_format=f"{tag}_cam{{camera}}_frame{{frame}}",
    )

    print(
        f"[riley-3d] Rendering {tag} (20deg stereo, threads={threads}, "
        f"sub_sample={sub_sample}, psf={psf_sigma}px)..."
    )
    riley.raster(mesh, (cam0, cam1), config, out_dir=str(case_out))
    print(f"[done] Saved stereo pairs to {case_out} & calib to {calib_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render 3D stereo dicstress speckle images via Riley"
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
    parser.add_argument(
        "--light-modes",
        nargs="+",
        choices=list(LIGHT_MODES),
        default=list(LIGHT_MODES),
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--speckle-px", type=float, default=4.0)
    parser.add_argument("--sub-sample", type=int, default=8)
    parser.add_argument("--psf-sigma", type=float, default=0.5)
    parser.add_argument("--stereo-angle", type=float, default=20.0)
    args = parser.parse_args()

    for name in args.cases:
        for stress_level in args.stress_levels:
            for light_mode in args.light_modes:
                render_case(
                    name,
                    stress_level,
                    light_mode,
                    threads=args.threads,
                    speckle_px=args.speckle_px,
                    sub_sample=args.sub_sample,
                    psf_sigma=args.psf_sigma,
                    stereo_angle_deg=args.stereo_angle,
                )


if __name__ == "__main__":
    main()
