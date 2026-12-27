"""Render dicperf 3D stereo hard-disk speckle images (5MPx & 24MPx)."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
from PIL import Image
import riley
from riley.python.meshconv import _extract_surface_with_node_idxs


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "out"

SENSORS = {
    "5MPx": ((2464, 2056), (3.45e-6, 3.45e-6)),
    "24MPx": ((5320, 4600), (2.74e-6, 2.74e-6)),
}


def write_calib_file(
    out_path: Path,
    pixels_num: tuple[int, int],
    pixels_size: tuple[float, float],
    focal_length: float,
    cam0_pos: tuple[float, float, float],
    cam1_pos: tuple[float, float, float],
    stereo_angle_deg: float,
    distort: bool,
) -> None:
    fx = focal_length / pixels_size[0]
    fy = focal_length / pixels_size[1]
    cx = 0.5 * pixels_num[0]
    cy = 0.5 * pixels_num[1]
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
    k1 = -0.05 if distort else 0.0
    k2 = 0.01 if distort else 0.0

    lines = [
        f"cam0_fx_px,{fx:.12f}",
        f"cam0_fy_px,{fy:.12f}",
        "cam0_fs_px,0.000000000000",
        f"cam0_cx_px,{cx:.12f}",
        f"cam0_cy_px,{cy:.12f}",
        f"cam0_k1,{k1}",
        f"cam0_k2,{k2}",
        "cam0_p1,0.0",
        "cam0_p2,0.0",
        "cam0_k3,0.0",
        f"cam1_fx_px,{fx:.12f}",
        f"cam1_fy_px,{fy:.12f}",
        "cam1_fs_px,0.000000000000",
        f"cam1_cx_px,{cx:.12f}",
        f"cam1_cy_px,{cy:.12f}",
        f"cam1_k1,{k1}",
        f"cam1_k2,{k2}",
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


def build_roi_from_ref(ref_path: Path, roi_bin_path: Path) -> None:
    """Create plate-with-hole binary ROI mask from noiseless cam0 frame 0."""
    with Image.open(ref_path) as im:
        arr = np.asarray(im)
    mask = (arr > 25).astype(np.uint8)
    mask.tofile(roi_bin_path)
    nz = int(mask.sum())
    pct = 100.0 * nz / mask.size
    print(f"[roi] Saved {roi_bin_path.name} ({nz} px, {pct:.1f}% of image)")


def render_res(
    res_name: str,
    *,
    num_frames: int,
    threads: int,
    speckle_px: float,
    sub_sample: int,
    psf_sigma: float,
    stereo_angle_deg: float,
    distort: bool,
) -> None:
    exodus_path = OUT_DIR / "platehole3d_plas_tension.e"
    if not exodus_path.exists():
        raise FileNotFoundError(
            f"Missing {exodus_path}. Run dicperf/run_fe_3d.py first."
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
    front_mask = is_planar_z & (
        np.abs(np.mean(face_z, axis=1) - target_z) < 1e-4
    )
    front_connect = np.ascontiguousarray(surf.connect[front_mask])
    p0 = surf.coords[front_connect[0, 0]]
    p1 = surf.coords[front_connect[0, 1]]
    p2 = surf.coords[front_connect[0, 2]]
    if np.cross(p1 - p0, p2 - p0)[2] < 0.0:
        front_connect = np.ascontiguousarray(
            front_connect[:, [0, 3, 2, 1, 7, 6, 5, 4]]
        )

    total_frames = sim.disp[0].shape[1]
    n_use = min(num_frames, total_frames)
    frame_idxs = list(range(n_use))
    disp = tuple(
        np.ascontiguousarray(item[node_idxs][:, frame_idxs])
        for item in sim.disp
    )

    pixels_num, pixels_size = SENSORS[res_name]
    focal_length = 50.0e-3
    fov_scale_factor = 0.65

    if distort:
        distort_model = {
            "distort_model": 1,
            "distort_k1": -0.05,
            "distort_k2": 0.01,
            "distort_k3": 0.0,
            "distort_p1": 0.0,
            "distort_p2": 0.0,
        }
    else:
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
    cam1_rot = (0.0, float(np.deg2rad(stereo_angle_deg)), 0.0)
    cam1_pos = riley.pos_frame_coords(
        sim.coords,
        pixels_num,
        pixels_size,
        focal_length,
        cam1_rot,
        fov_scale=fov_scale_factor,
    )

    calib_path = OUT_DIR / f"calib_stereo_{res_name}.txt"
    write_calib_file(
        calib_path,
        pixels_num,
        pixels_size,
        focal_length,
        cam0_pos,
        cam1_pos,
        stereo_angle_deg,
        distort,
    )

    standoff = abs(float(cam0_pos[2]) - float(roi_pos[2]))
    mm_per_px = standoff * pixels_size[0] / focal_length

    xy = np.ascontiguousarray(surf.coords[:, :2], dtype=np.float64)
    xy_min = np.min(xy, axis=0)
    xy_span = float(np.max(np.max(xy, axis=0) - xy_min))
    uvs = np.ascontiguousarray((xy - xy_min) / xy_span, dtype=np.float64)

    radius_uv = 0.006 * (speckle_px / 4.0) * (2464.0 / float(pixels_num[0]))
    coverage = 0.4
    occupancy = 0.85
    jitter_uv = 0.25 * radius_uv
    disk_shader = riley.SpeckleShader(
        uvs=uvs,
        params=riley.Disk2DParams(
            foreground=0.2,
            background=0.8,
            coverage=coverage,
            radius=radius_uv,
            occupancy=occupancy,
            jitter=jitter_uv,
            edge_softness=0.0,
        ),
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
        disp=disp,
        shaders=riley.MeshShaderSet(mono=disk_shader),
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
    cam1 = copy.deepcopy(cam0)
    cam1.pos_world = cam1_pos
    cam1.rot_world = cam1_rot

    tag = f"tension_{res_name}_3d"
    case_out = OUT_DIR / tag
    case_out.mkdir(parents=True, exist_ok=True)
    tmp_out = case_out / "_tmp"
    tmp_out.mkdir(parents=True, exist_ok=True)

    chunk_size = 4 if res_name == "5MPx" else 1
    n_workers = min(threads, chunk_size * 2)
    print(
        f"[riley-3d] Rendering {tag} ({pixels_num[0]}x{pixels_num[1]}, "
        f"20deg stereo, {n_use} frames in chunks of {chunk_size}, "
        f"disk={speckle_px:.1f}px, psf={psf_sigma:.1f}px, "
        f"threads={n_workers})..."
    )

    for start in range(0, n_use, chunk_size):
        end = min(start + chunk_size, n_use)
        c_disp = tuple(
            np.ascontiguousarray(item[:, start:end]) for item in disp
        )
        c_mesh = riley.create_mesh(
            convention=riley.ConnectConvention(
                elem_type=surf.elem_type,
                elem_axis=riley.EConnectAxis.ROW,
                index_base=0,
                node_order=riley.ENodeOrder.EXODUS,
            ),
            mesh_type=riley.MeshType.quad8,
            coords=surf.coords,
            connect=front_connect,
            disp=c_disp,
            shaders=riley.MeshShaderSet(mono=disk_shader),
        )
        config = riley.RasterConfig(
            parallel=n_workers,
            save_strategy=riley.SaveStrategy.disk,
            output_name_format="chunk_cam{camera}_frame{frame}",
        )
        riley.raster(c_mesh, (cam0, cam1), config, out_dir=str(tmp_out))
        for local_idx in range(end - start):
            for cam_idx in (0, 1):
                src = tmp_out / f"chunk_cam{cam_idx}_frame{local_idx}.tiff"
                dst = (
                    case_out
                    / f"{tag}_cam{cam_idx}_frame{start + local_idx}.tiff"
                )
                src.replace(dst)

    tmp_out.rmdir()
    ref_tiff = case_out / f"{tag}_cam0_frame0.tiff"
    build_roi_from_ref(ref_tiff, OUT_DIR / f"roi_mask_{res_name}_3d.bin")
    print(f"[done] Saved stereo pairs to {case_out} & calib to {calib_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render dicperf 3D stereo hard-disk speckle images"
    )
    parser.add_argument(
        "--res",
        nargs="+",
        choices=list(SENSORS.keys()),
        default=list(SENSORS.keys()),
    )
    parser.add_argument("--frames", type=int, default=65)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--speckle-px", type=float, default=4.0)
    parser.add_argument("--sub-sample", type=int, default=4)
    parser.add_argument("--psf-sigma", type=float, default=1.0)
    parser.add_argument("--stereo-angle", type=float, default=20.0)
    parser.add_argument("--distort", action="store_true")
    args = parser.parse_args()

    for res_name in args.res:
        render_res(
            res_name,
            num_frames=args.frames,
            threads=args.threads,
            speckle_px=args.speckle_px,
            sub_sample=args.sub_sample,
            psf_sigma=args.psf_sigma,
            stereo_angle_deg=args.stereo_angle,
            distort=args.distort,
        )


if __name__ == "__main__":
    main()
