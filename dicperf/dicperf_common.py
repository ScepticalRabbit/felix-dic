"""Shared helpers for dicperf check and benchmark scripts."""

from __future__ import annotations

from datetime import datetime
import re
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
OUT_DIR = HERE / "out"
TIMES_DIR = HERE / "dic_perf_times"
GPU_PERF_DIR = REPO_ROOT / "out" / "gpu_perf"
FELIX_EXE = HERE / "run_dicperf"

SENSORS = {
    "5MPx": (2464, 2056),
    "24MPx": (5320, 4600),
}

FELIX_STRATEGIES = (
    "rast_rel_simd",
    "reliability_simd",
    "raster_repair_gpu",
)

PYVALE_METHODS = (
    "MULTIWINDOW_RG",
)

# Default frame counts per resolution.
DEFAULT_FRAMES = {
    "5MPx": 8,
    "24MPx": 4,
}


def load_roi(res_name: str, mode: str) -> np.ndarray:
    """Load binary ROI mask as bool array of shape (height, width)."""
    width, height = SENSORS[res_name]
    path = OUT_DIR / f"roi_mask_{res_name}_{mode}.bin"
    return np.fromfile(path, dtype=np.uint8).reshape(height, width) > 0


def find_interior_seed(
    roi_mask: np.ndarray,
    margin: int = 40,
) -> tuple[int, int]:
    """Find a valid ROI seed point well away from the hole and edges."""
    height, width = roi_mask.shape
    cx = width // 2
    # Scan upward from the bottom edge along the centerline (below the hole).
    for yy in range(height - margin - 1, margin, -1):
        patch = roi_mask[
            yy - margin : yy + margin + 1,
            cx - margin : cx + margin + 1,
        ]
        if patch.all():
            return (cx, yy)
    # Fallback: any valid pixel.
    ys, xs = np.nonzero(roi_mask)
    return (int(xs[len(xs) // 2]), int(ys[len(ys) // 2]))


def run_felix_cli(
    *,
    mode: str,
    res_name: str,
    frames: int,
    strategy: str,
    seed_strategy: str = "fft_multi_win",
    subset_size: int = 31,
    subset_step: int = 15,
    threads: int = 8,
    save_dir: Path | None = None,
) -> tuple[float, int, int]:
    """Invoke ./dicperf/run_dicperf and return (elapsed_ms, num_ss, valid)."""
    if not FELIX_EXE.exists():
        raise FileNotFoundError(
            f"Missing {FELIX_EXE}. Run dicperf/compile_felix.py first."
        )
    width, height = SENSORS[res_name]
    prefix = f"tension_{res_name}_{mode}_noise"
    img_dir = OUT_DIR / prefix
    roi_path = OUT_DIR / f"roi_mask_{res_name}_{mode}.bin"
    roi_mask = load_roi(res_name, mode)
    seed_x, seed_y = find_interior_seed(roi_mask)

    cmd = [
        str(FELIX_EXE),
        "--mode",
        mode,
        "--img-dir",
        str(img_dir),
        "--prefix",
        prefix,
        "--roi",
        str(roi_path),
        "--width",
        str(width),
        "--height",
        str(height),
        "--frames",
        str(frames),
        "--strategy",
        strategy,
        "--seed-strategy",
        seed_strategy,
        "--subset-size",
        str(subset_size),
        "--subset-step",
        str(subset_step),
        "--threads",
        str(threads),
        "--seed-x",
        str(seed_x),
        "--seed-y",
        str(seed_y),
    ]
    if mode == "3d":
        calib_path = OUT_DIR / f"calib_stereo_{res_name}.txt"
        cmd.extend(["--calib", str(calib_path)])
    if save_dir is not None:
        cmd.extend(["--save-dir", str(save_dir)])
    if strategy in ("raster_gpu", "raster_repair_gpu"):
        GPU_PERF_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = (
            GPU_PERF_DIR / f"gpu_profile_{ts}_{res_name}_{mode}_{strategy}.csv"
        )
        cmd.extend(["--gpu-profile-csv", str(csv_path)])

    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"run_dicperf failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    combined = proc.stdout + "\n" + proc.stderr
    match = re.search(
        r"RESULT\s+mode=\S+\s+strategy=\S+\s+frames=\d+\s+"
        r"num_ss=(\d+)\s+valid=(\d+)\s+elapsed_ms=([0-9.]+)",
        combined,
    )
    if not match:
        raise RuntimeError(f"Could not parse run_dicperf output:\n{combined}")
    num_ss = int(match.group(1))
    valid = int(match.group(2))
    elapsed_ms = float(match.group(3))
    return elapsed_ms, num_ss, valid


def load_felix_bin(save_dir: Path, is_3d: bool = False) -> dict[str, np.ndarray]:
    """Load last-frame binary outputs written by run_dicperf --save-dir."""
    data = {
        "ss_x": np.fromfile(save_dir / "ss_x.bin", dtype=np.int32),
        "ss_y": np.fromfile(save_dir / "ss_y.bin", dtype=np.int32),
        "u": np.fromfile(save_dir / "u.bin", dtype=np.float64),
        "v": np.fromfile(save_dir / "v.bin", dtype=np.float64),
        "cost": np.fromfile(save_dir / "cost.bin", dtype=np.float64),
    }
    if is_3d:
        for key in ("u_mm", "v_mm", "w_mm"):
            path = save_dir / f"{key}.bin"
            if path.exists():
                data[key] = np.fromfile(path, dtype=np.float64)
    return data


def scatter_to_image(
    ss_x: np.ndarray,
    ss_y: np.ndarray,
    vals: np.ndarray,
    shape: tuple[int, int],
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Map subset values onto a dense (ny, nx) subset grid."""
    _ = shape
    ux = np.unique(ss_x)
    uy = np.unique(ss_y)
    grid = np.full((uy.size, ux.size), np.nan, dtype=np.float64)
    ix = np.searchsorted(ux, ss_x)
    iy = np.searchsorted(uy, ss_y)
    grid[iy, ix] = vals
    return grid, (int(ux[0]), int(ux[-1]), int(uy[-1]), int(uy[0]))


def plot_side_by_side_diff(
    ss_x: np.ndarray,
    ss_y: np.ndarray,
    left_vals: np.ndarray,
    right_vals: np.ndarray,
    shape: tuple[int, int],
    *,
    left_title: str,
    right_title: str,
    diff_title: str,
    cbar_label: str,
    out_path: Path,
) -> None:
    """Save a 3-panel (CPU, GPU, GPU-CPU diff) matplotlib figure."""
    left_grid, extent = scatter_to_image(ss_x, ss_y, left_vals, shape)
    right_grid, _ = scatter_to_image(ss_x, ss_y, right_vals, shape)
    diff_grid = right_grid - left_grid

    valid_both = np.isfinite(left_grid) & np.isfinite(right_grid)
    if np.any(valid_both):
        vmin = float(np.nanpercentile(left_grid[valid_both], 1))
        vmax = float(np.nanpercentile(left_grid[valid_both], 99))
        d_vals = diff_grid[valid_both]
        rmse = float(np.sqrt(np.mean(d_vals**2)))
        max_abs = float(np.max(np.abs(d_vals)))
        dlim = max(float(np.nanpercentile(np.abs(d_vals), 99)), 1e-6)
    else:
        vmin, vmax, rmse, max_abs, dlim = 0.0, 1.0, np.nan, np.nan, 1.0

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=150)
    im0 = axes[0].imshow(
        left_grid, origin="upper", cmap="viridis",
        vmin=vmin, vmax=vmax, extent=extent,
    )
    axes[0].set_title(left_title)
    axes[0].set_xlabel("x [px]")
    axes[0].set_ylabel("y [px]")
    fig.colorbar(im0, ax=axes[0], label=cbar_label)

    im1 = axes[1].imshow(
        right_grid, origin="upper", cmap="viridis",
        vmin=vmin, vmax=vmax, extent=extent,
    )
    axes[1].set_title(right_title)
    axes[1].set_xlabel("x [px]")
    fig.colorbar(im1, ax=axes[1], label=cbar_label)

    im2 = axes[2].imshow(
        diff_grid, origin="upper", cmap="coolwarm",
        vmin=-dlim, vmax=dlim, extent=extent,
    )
    axes[2].set_title(f"{diff_title}\nRMSE={rmse:.4e}, max={max_abs:.4e}")
    axes[2].set_xlabel("x [px]")
    fig.colorbar(im2, ax=axes[2], label=f"diff {cbar_label}")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
