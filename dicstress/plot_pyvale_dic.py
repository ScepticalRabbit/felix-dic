"""Run pyvale 2D DIC on dicstress cases and save matplotlib maps."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pyvale import dic


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "out"
SRC_CASES = (
    "tension_stressmed_perlin_grad_2d_noise",
    "tension_shear_stressmed_perlin_grad_2d_noise",
    "tension_stresshigh_perlin_grad_2d_noise",
    "tension_shear_stresshigh_perlin_grad_2d_noise",
)


def to_grid(
    ss_x: np.ndarray,
    ss_y: np.ndarray,
    vals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ux = np.unique(ss_x)
    uy = np.unique(ss_y)
    grid = np.full((uy.size, ux.size), np.nan, dtype=np.float64)
    ix = np.searchsorted(ux, ss_x)
    iy = np.searchsorted(uy, ss_y)
    grid[iy, ix] = vals
    return ux, uy, grid


def plot_field(
    ss_x: np.ndarray,
    ss_y: np.ndarray,
    vals: np.ndarray,
    title: str,
    cbar_label: str,
    out_path: Path,
) -> None:
    ux, uy, grid = to_grid(ss_x, ss_y, vals)
    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=150)
    im = ax.imshow(
        grid,
        origin="upper",
        cmap="viridis",
        extent=[ux[0], ux[-1], uy[-1], uy[0]],
    )
    ax.set_title(title)
    ax.set_xlabel("x [px]")
    ax.set_ylabel("y [px]")
    fig.colorbar(im, ax=ax, label=cbar_label)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_case(src_name: str, roi_mask: np.ndarray, seed: list[int]) -> None:
    src_dir = OUT_DIR / src_name
    ref = np.asarray(Image.open(src_dir / f"{src_name}_cam0_frame0.tiff"))
    defo = np.asarray(Image.open(src_dir / f"{src_name}_cam0_frame1.tiff"))
    dst_dir = OUT_DIR / f"pyvale_dic_{src_name}"
    dst_dir.mkdir(parents=True, exist_ok=True)

    for method in ("MULTIWINDOW", "MULTIWINDOW_RG"):
        tag = method.lower()
        try:
            res = dic.calculate_2d(
                reference=ref,
                deformed=defo,
                roi_mask=roi_mask,
                seed=seed,
                subset_size=31,
                subset_step=15,
                max_displacement=600,
                correlation_criteria="ZNSSD",
                shape_function="AFFINE",
                method=method,
                optimizer="ICGN",
                threshold=0.9,
                num_threads=8,
                output_results=False,
                print_level=0,
            )
        except RuntimeError as exc:
            print(f"[pyvale] {src_name} {method}: FAILED ({exc})")
            continue

        ss_x = np.ravel(res.ss_x)
        ss_y = np.ravel(res.ss_y)
        u = np.ravel(res.u_px[0])
        v = np.ravel(res.v_px[0])
        cost = np.ravel(res.cost[0])
        valid = np.isfinite(u) & np.isfinite(cost)
        print(
            f"[pyvale] {src_name} {method}: "
            f"valid={int(valid.sum())}/{u.size} -> {dst_dir}"
        )
        plot_field(
            ss_x, ss_y, u, f"{src_name} ({method}) u_px", "u [px]",
            dst_dir / f"{tag}_u_px.png",
        )
        plot_field(
            ss_x, ss_y, v, f"{src_name} ({method}) v_px", "v [px]",
            dst_dir / f"{tag}_v_px.png",
        )
        plot_field(
            ss_x, ss_y, cost, f"{src_name} ({method}) cost", "ZNSSD cost",
            dst_dir / f"{tag}_cost.png",
        )


def main() -> None:
    roi_mask = (
        np.fromfile(OUT_DIR / "roi_mask.bin", dtype=np.uint8)
        .reshape(2056, 2464)
        .astype(bool)
    )
    seed = [1231, 491]
    for src_name in SRC_CASES:
        run_case(src_name, roi_mask, seed)


if __name__ == "__main__":
    main()
