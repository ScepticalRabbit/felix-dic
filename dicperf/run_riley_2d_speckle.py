"""Render dicperf 2D hard-disk speckle images (5MPx & 24MPx) via Riley."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import riley


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "out"

# Sony Pregius machine vision sensors:
# - 5MPx:  Sony IMX250/IMX264 (2464 x 2056, 3.45 um)
# - 24MPx: Sony IMX530/IMX540 (5320 x 4600, 2.74 um)
SENSORS = {
    "5MPx": ((2464, 2056), (3.45e-6, 3.45e-6)),
    "24MPx": ((5320, 4600), (2.74e-6, 2.74e-6)),
}


def build_roi_from_ref(ref_path: Path, roi_bin_path: Path) -> None:
    """Create plate-with-hole binary ROI mask from noiseless frame 0."""
    with Image.open(ref_path) as im:
        arr = np.asarray(im)
    # Plate foreground/background is [0.2, 0.8] -> [51, 204] GL;
    # background and hole are 0 GL (with 1px PSF blur at edges).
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
    distort: bool,
) -> None:
    exodus_path = OUT_DIR / "platehole2d_plas_tension.e"
    if not exodus_path.exists():
        raise FileNotFoundError(
            f"Missing {exodus_path}. Run dicperf/run_fe_2d.py first."
        )

    sim = riley.load_exodus(
        exodus_path,
        disp_keys=("disp_x", "disp_y"),
    )
    block = sim.elem_blocks["connect1"]
    assert sim.disp is not None

    total_frames = sim.disp[0].shape[1]
    n_use = min(num_frames, total_frames)
    frame_idxs = list(range(n_use))
    zeros_z = np.zeros((sim.coords.shape[0], n_use), dtype=np.float64)
    disp = (
        sim.disp[0][:, frame_idxs],
        sim.disp[1][:, frame_idxs],
        zeros_z,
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

    standoff = abs(float(cam0_pos[2]) - float(roi_pos[2]))
    mm_per_px = standoff * pixels_size[0] / focal_length

    xy = np.ascontiguousarray(sim.coords[:, :2], dtype=np.float64)
    xy_min = np.min(xy, axis=0)
    xy_span = float(np.max(np.max(xy, axis=0) - xy_min))
    uvs = np.ascontiguousarray((xy - xy_min) / xy_span, dtype=np.float64)

    # Hard disk speckle (~4 px diameter at 5MPx -> radius_uv ~ 0.006).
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
            elem_type=block.elem_type,
            elem_axis=riley.EConnectAxis.ROW,
            index_base=1,
            node_order=riley.ENodeOrder.EXODUS,
        ),
        mesh_type=riley.MeshType.quad8,
        coords=sim.coords,
        connect=block.connect,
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

    tag = f"tension_{res_name}_2d"
    case_out = OUT_DIR / tag
    case_out.mkdir(parents=True, exist_ok=True)
    tmp_out = case_out / "_tmp"
    tmp_out.mkdir(parents=True, exist_ok=True)

    chunk_size = 8 if res_name == "5MPx" else 2
    n_workers = min(threads, chunk_size)
    print(
        f"[riley-2d] Rendering {tag} ({pixels_num[0]}x{pixels_num[1]}, "
        f"{n_use} frames in chunks of {chunk_size}, disk={speckle_px:.1f}px, "
        f"psf={psf_sigma:.1f}px, threads={n_workers})..."
    )

    for start in range(0, n_use, chunk_size):
        end = min(start + chunk_size, n_use)
        c_disp = (
            np.ascontiguousarray(disp[0][:, start:end]),
            np.ascontiguousarray(disp[1][:, start:end]),
            np.ascontiguousarray(disp[2][:, start:end]),
        )
        c_mesh = riley.create_mesh(
            convention=riley.ConnectConvention(
                elem_type=block.elem_type,
                elem_axis=riley.EConnectAxis.ROW,
                index_base=1,
                node_order=riley.ENodeOrder.EXODUS,
            ),
            mesh_type=riley.MeshType.quad8,
            coords=sim.coords,
            connect=block.connect,
            disp=c_disp,
            shaders=riley.MeshShaderSet(mono=disk_shader),
        )
        config = riley.RasterConfig(
            parallel=n_workers,
            save_strategy=riley.SaveStrategy.disk,
            output_name_format="chunk_cam{camera}_frame{frame}",
        )
        riley.raster(c_mesh, (cam0,), config, out_dir=str(tmp_out))
        for local_idx in range(end - start):
            src = tmp_out / f"chunk_cam0_frame{local_idx}.tiff"
            dst = case_out / f"{tag}_cam0_frame{start + local_idx}.tiff"
            src.replace(dst)

    tmp_out.rmdir()
    ref_tiff = case_out / f"{tag}_cam0_frame0.tiff"
    build_roi_from_ref(ref_tiff, OUT_DIR / f"roi_mask_{res_name}_2d.bin")
    print(f"[done] Saved images to {case_out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render dicperf 2D hard-disk speckle images via Riley"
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
            distort=args.distort,
        )


if __name__ == "__main__":
    main()
