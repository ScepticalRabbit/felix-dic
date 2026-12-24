"""Render dicstress 2D/stereo speckle images via Riley ShaderPipe."""

from __future__ import annotations

import argparse
import copy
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
LIGHT_MODES = ("perlin", "perlin_grad")


def render_case(
    name: str,
    stress_level: str,
    light_mode: str,
    *,
    stereo: bool,
    threads: int,
    speckle_px: float,
    sub_sample: int,
    psf_sigma: float,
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

    # Pick undeformed (frame 0) and target deformation fraction frame.
    y_max = float(np.max(sim.coords[:, 1]))
    top_mask = sim.coords[:, 1] > (y_max - 1e-3)
    uy_top = np.mean(sim.disp[1][top_mask, :], axis=0)
    target_uy = STRESS_LEVELS[stress_level][name] * float(uy_top[-1])
    def_idx = int(np.argmin(np.abs(uy_top - target_uy)))
    frame_idxs = [0, def_idx]
    zeros_z = np.zeros((sim.coords.shape[0], len(frame_idxs)), dtype=np.float64)
    disp = (
        sim.disp[0][:, frame_idxs],
        sim.disp[1][:, frame_idxs],
        zeros_z,
    )

    # 5 MPx camera copied from Riley demo03_dicuq.
    pixels_num = (2464, 2056)
    pixels_size = (3.45e-6, 3.45e-6)
    focal_length = 50.0e-3
    fov_scale_factor = 0.65
    stereo_angle_deg = 20.0
    # Pinhole camera (no lens distortion for clean pixel-space ground truth).
    distort_model = {
        "distort_model": 0,
        "distort_k1": 0.0,
        "distort_k2": 0.0,
        "distort_k3": 0.0,
        "distort_p1": 0.0,
        "distort_p2": 0.0,
    }

    roi_pos = riley.roi_cent_from_coords(sim.coords)
    cam0_pos = riley.pos_frame_coords(
        sim.coords,
        pixels_num,
        pixels_size,
        focal_length,
        (0.0, 0.0, 0.0),
        fov_scale=fov_scale_factor,
    )

    # Convert desired speckle size in pixels to physical plate units (mm).
    standoff = abs(float(cam0_pos[2]) - float(roi_pos[2]))
    mm_per_px = standoff * pixels_size[0] / focal_length
    cell_size_mm = speckle_px * mm_per_px

    # Normalize UVs uniformly into [0, 1]; Perlin cell_size is in plate mm.
    xy = np.ascontiguousarray(sim.coords[:, :2], dtype=np.float64)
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
        # Global linear lighting gradient across 25x35 mm plate (~0.35 to 1.0).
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
            elem_type=block.elem_type,
            elem_axis=riley.EConnectAxis.ROW,
            index_base=1,
            node_order=riley.ENodeOrder.EXODUS,
        ),
        mesh_type=riley.MeshType.quad8,
        coords=sim.coords,
        connect=block.connect,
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
        **distort_model,
    )

    cameras: tuple[riley.Camera, ...] = (cam0,)
    if stereo:
        cam1_rot = (0.0, float(np.deg2rad(stereo_angle_deg)), 0.0)
        cam1_pos = riley.pos_frame_coords(
            sim.coords,
            pixels_num,
            pixels_size,
            focal_length,
            cam1_rot,
            fov_scale=fov_scale_factor,
        )
        cam1 = copy.deepcopy(cam0)
        cam1.pos_world = cam1_pos
        cam1.rot_world = cam1_rot
        cameras = (cam0, cam1)

    view_tag = "stereo" if stereo else "2d"
    tag = f"{name}_{stress_level}_{light_mode}_{view_tag}"
    case_out = OUT_DIR / tag
    case_out.mkdir(parents=True, exist_ok=True)

    config = riley.RasterConfig(
        parallel=threads,
        save_strategy=riley.SaveStrategy.disk,
        output_name_format=f"{tag}_cam{{camera}}_frame{{frame}}",
    )

    print(
        f"[riley] Rendering {tag} (threads={threads}, sub_sample={sub_sample}, "
        f"psf={psf_sigma}px, cell_size={cell_size_mm:.4f}mm ~ "
        f"{speckle_px:.1f}px)..."
    )
    riley.raster(mesh, cameras, config, out_dir=str(case_out))
    print(f"[done] Saved images to {case_out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render dicstress speckle images using Riley"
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
    parser.add_argument(
        "--light-modes",
        nargs="+",
        choices=list(LIGHT_MODES),
        default=list(LIGHT_MODES),
    )
    parser.add_argument("--stereo", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--speckle-px", type=float, default=4.0)
    parser.add_argument("--sub-sample", type=int, default=8)
    parser.add_argument("--psf-sigma", type=float, default=0.5)
    args = parser.parse_args()

    for name in args.cases:
        for stress_level in args.stress_levels:
            for light_mode in args.light_modes:
                render_case(
                    name,
                    stress_level,
                    light_mode,
                    stereo=args.stereo,
                    threads=args.threads,
                    speckle_px=args.speckle_px,
                    sub_sample=args.sub_sample,
                    psf_sigma=args.psf_sigma,
                )


if __name__ == "__main__":
    main()
